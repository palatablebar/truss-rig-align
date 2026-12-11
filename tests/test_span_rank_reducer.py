"""Unit tests for span_rank_reducer fixed-point shard accumulation and retraction."""

from __future__ import annotations

import random
import unittest

from truss_rig_align.rig_load_scaler import ScaledCandidate
from truss_rig_align.span_rank_reducer import RankFeatureConfig, SpanRankReducerService


class TestSpanRankReducer(unittest.TestCase):
    """Verify 10^9 fixed-point equivalence, tie-breaking, version guards, and retraction."""

    def setUp(self) -> None:
        self.reducer = SpanRankReducerService(RankFeatureConfig(rule_version=1))

    def _scaled(
        self,
        cid: str,
        span: str = "SPAN-A",
        fit: float = 0.85,
        z_load: float = 0.25,
        z_moment: float = -0.15,
        ecc: float = 0.06,
        rule_version: int = 1,
    ) -> ScaledCandidate:
        return ScaledCandidate(
            candidate_id=cid,
            span_id=span,
            hoist_point_id="HP-01",
            event_ts=1730000000.0,
            shard_id="shard-0",
            raw_load_kn=50.0,
            raw_moment_knm=15.0,
            z_load=z_load,
            z_moment=z_moment,
            utilization_ratio=0.5,
            eccentricity_ratio=ecc,
            base_fit_score=fit,
            rule_version=rule_version,
        )

    def test_five_topology_fixed_point_accumulation_is_bit_exact(self) -> None:
        items = [
            self._scaled(
                f"C-{i:02d}",
                span="SPAN-A" if i % 2 == 0 else "SPAN-B",
                fit=0.70 + (i % 5) * 0.041,
                z_load=(i - 7) * 0.173,
                z_moment=(5 - i) * 0.129,
                ecc=0.03 + (i % 4) * 0.025,
            )
            for i in range(15)
        ]

        # Single-record streaming
        acc_single = self.reducer.new_accumulator()
        for item in items:
            self.reducer.add_candidates(acc_single, (item,))

        # Micro-batch size 4
        acc_micro = self.reducer.new_accumulator()
        for idx in range(0, len(items), 4):
            self.reducer.add_candidates(acc_micro, items[idx : idx + 4])

        # Full batch
        acc_full = self.reducer.new_accumulator()
        self.reducer.add_candidates(acc_full, items)

        # Shuffled
        shuffled = list(items)
        random.Random(12345).shuffle(shuffled)
        acc_shuf = self.reducer.new_accumulator()
        self.reducer.add_candidates(acc_shuf, shuffled)

        # Multi-shard merge
        shard_accs = []
        for s_idx in range(3):
            sa = self.reducer.new_accumulator()
            self.reducer.add_candidates(sa, items[s_idx::3])
            shard_accs.append(sa)
        acc_shard = self.reducer.merge_accumulators(shard_accs)

        summaries = [
            self.reducer.finalize_ranking(a)
            for a in (acc_single, acc_micro, acc_full, acc_shuf, acc_shard)
        ]
        digests = {s.digest for s in summaries}
        self.assertEqual(len(digests), 1)
        for s in summaries[1:]:
            self.assertEqual(s.sum_aligned_score, summaries[0].sum_aligned_score)
            self.assertEqual(
                [c.candidate_id for c in s.ranked_candidates],
                [c.candidate_id for c in summaries[0].ranked_candidates],
            )

    def test_canonical_tie_break_orders_equal_scores_deterministically(self) -> None:
        tied = [
            self._scaled("C-03", span="SPAN-B", fit=0.80, z_load=0.1, z_moment=0.1, ecc=0.05),
            self._scaled("C-02", span="SPAN-A", fit=0.80, z_load=0.1, z_moment=0.1, ecc=0.05),
            self._scaled("C-01", span="SPAN-A", fit=0.80, z_load=0.1, z_moment=0.1, ecc=0.05),
        ]
        acc = self.reducer.new_accumulator()
        self.reducer.add_candidates(acc, tied)
        summary = self.reducer.finalize_ranking(acc)
        self.assertEqual(
            [(c.span_id, c.candidate_id) for c in summary.ranked_candidates],
            [("SPAN-A", "C-01"), ("SPAN-A", "C-02"), ("SPAN-B", "C-03")],
        )

    def test_retract_candidate_restores_exact_prior_accumulator_state(self) -> None:
        base_items = [self._scaled("C-1", fit=0.9), self._scaled("C-2", fit=0.7)]
        extra = self._scaled("C-LATE", fit=0.95, z_load=0.05)

        acc_ref = self.reducer.new_accumulator()
        self.reducer.add_candidates(acc_ref, base_items)
        ref_summary = self.reducer.finalize_ranking(acc_ref)

        acc_live = self.reducer.new_accumulator()
        self.reducer.add_candidates(acc_live, base_items)
        self.reducer.add_candidates(acc_live, (extra,))
        self.assertTrue(self.reducer.retract_candidate(acc_live, "C-LATE"))
        self.assertFalse(self.reducer.retract_candidate(acc_live, "C-MISSING"))
        restored_summary = self.reducer.finalize_ranking(acc_live)

        self.assertEqual(restored_summary.digest, ref_summary.digest)
        self.assertEqual(restored_summary.sum_aligned_score, ref_summary.sum_aligned_score)
        self.assertEqual(restored_summary.retracted_count, 1)

    def test_rejects_mismatched_rule_version_candidate_or_shard(self) -> None:
        acc_v1 = self.reducer.new_accumulator()
        with self.assertRaises(ValueError):
            self.reducer.add_candidates(acc_v1, (self._scaled("C-V2", rule_version=2),))

        self.reducer.sync_config(RankFeatureConfig(rule_version=2))
        with self.assertRaises(ValueError):
            self.reducer.merge_accumulators((acc_v1,))

    def test_duplicate_candidate_id_overwrites_cleanly_without_double_counting(self) -> None:
        acc = self.reducer.new_accumulator()
        self.reducer.add_candidates(acc, (self._scaled("C-1", fit=0.60),))
        self.reducer.add_candidates(acc, (self._scaled("C-1", fit=0.90),))
        summary = self.reducer.finalize_ranking(acc)
        self.assertEqual(summary.candidate_count, 1)
        expected_entry = self.reducer.quantize_candidate(self._scaled("C-1", fit=0.90))
        self.assertEqual(acc.total_score_fp, expected_entry.score_fp)

    def test_empty_accumulator_finalizes_to_zero_mean(self) -> None:
        acc = self.reducer.new_accumulator()
        summary = self.reducer.finalize_ranking(acc)
        self.assertEqual(summary.candidate_count, 0)
        self.assertEqual(summary.mean_aligned_score, 0.0)
        self.assertEqual(summary.ranked_candidates, ())


if __name__ == "__main__":
    unittest.main()
