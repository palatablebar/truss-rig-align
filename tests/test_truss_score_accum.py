"""Unit tests for truss_score_accum micro-batch gradient accumulation and version isolation."""

from __future__ import annotations

import unittest

from truss_rig_align.span_rank_reducer import RankedCandidate
from truss_rig_align.truss_score_accum import (
    ScoreOptimConfig,
    TrussScoreAccumulatorService,
    WeightVector,
)


class TestTrussScoreAccum(unittest.TestCase):
    """Verify micro/full gradient parity, L2 clipping, LR decay, and version purge."""

    def _init_weights(self, rule_version: int = 1) -> WeightVector:
        return WeightVector(
            weight_fit=0.45,
            weight_load_balance=0.25,
            weight_moment_margin=0.20,
            weight_eccentricity_penalty=0.10,
            step=0,
            rule_version=rule_version,
        )

    def _ranked(
        self,
        cid: str,
        score: float = 0.35,
        fit: float = 0.85,
        z_load: float = 0.4,
        z_moment: float = 0.3,
        ecc: float = 0.08,
        util: float = 0.60,
        rule_version: int = 1,
    ) -> RankedCandidate:
        return RankedCandidate(
            rank=1,
            candidate_id=cid,
            span_id="SPAN-A",
            hoist_point_id="HP-01",
            aligned_score=score,
            fixed_point_score=int(round(score * 1_000_000_000)),
            utilization_ratio=util,
            eccentricity_ratio=ecc,
            z_load=z_load,
            z_moment=z_moment,
            base_fit_score=fit,
            rule_version=rule_version,
        )

    def test_micro_batch_and_full_batch_produce_identical_weight_step(self) -> None:
        batch = [
            self._ranked(f"C-{i}", score=0.2 + i * 0.07, fit=0.75 + i * 0.03, z_load=0.2 * i)
            for i in range(8)
        ]
        cfg = ScoreOptimConfig(rule_version=1, base_lr=0.05, max_grad_norm=5.0)
        svc_full = TrussScoreAccumulatorService(self._init_weights(), cfg)
        svc_full.accumulate_candidates(batch)
        rec_full = svc_full.apply_accumulated_step()

        svc_micro = TrussScoreAccumulatorService(self._init_weights(), cfg)
        for idx in range(0, len(batch), 2):
            svc_micro.accumulate_candidates(batch[idx : idx + 2])
        rec_micro = svc_micro.apply_accumulated_step()

        self.assertEqual(rec_full.weights_after, rec_micro.weights_after)
        self.assertEqual(rec_full.raw_grad_norm, rec_micro.raw_grad_norm)

    def test_gradient_norm_clipping_caps_large_updates(self) -> None:
        extreme = [self._ranked("C-BIG", score=-25.0, fit=10.0, z_load=8.0, z_moment=6.0)]
        cfg = ScoreOptimConfig(rule_version=1, max_grad_norm=0.25)
        svc = TrussScoreAccumulatorService(self._init_weights(), cfg)
        svc.accumulate_candidates(extreme)
        receipt = svc.apply_accumulated_step()
        self.assertTrue(receipt.was_clipped)
        self.assertGreater(receipt.raw_grad_norm, 0.25)
        self.assertAlmostEqual(receipt.clipped_grad_norm, 0.25, places=12)

    def test_learning_rate_decays_monotonically_with_step(self) -> None:
        cfg = ScoreOptimConfig(rule_version=1, base_lr=0.1, decay_rate=0.5)
        svc = TrussScoreAccumulatorService(self._init_weights(), cfg)
        lr0 = svc.effective_learning_rate(0)
        lr1 = svc.effective_learning_rate(1)
        lr4 = svc.effective_learning_rate(4)
        self.assertGreater(lr0, lr1)
        self.assertGreater(lr1, lr4)
        self.assertAlmostEqual(lr4, 0.1 / 3.0, places=12)

    def test_sync_rule_version_discards_uncommitted_stale_gradients(self) -> None:
        svc = TrussScoreAccumulatorService(self._init_weights(1), ScoreOptimConfig(rule_version=1))
        svc.accumulate_candidates([self._ranked("C-1"), self._ranked("C-2"), self._ranked("C-3")])
        self.assertEqual(svc.buffer.sample_count, 3)

        discarded = svc.sync_rule_version(2, self._init_weights(2))
        self.assertEqual(discarded, 3)
        self.assertEqual(svc.buffer.sample_count, 0)
        self.assertEqual(svc.discarded_stale_samples, 3)
        self.assertEqual(svc.weights.rule_version, 2)

    def test_rejects_stale_candidate_from_previous_rule_version(self) -> None:
        svc = TrussScoreAccumulatorService(self._init_weights(2), ScoreOptimConfig(rule_version=2))
        with self.assertRaises(ValueError):
            svc.accumulate_candidates([self._ranked("C-OLD", rule_version=1)])

    def test_empty_buffer_step_is_noop(self) -> None:
        svc = TrussScoreAccumulatorService(self._init_weights(1), ScoreOptimConfig(rule_version=1))
        receipt = svc.apply_accumulated_step()
        self.assertEqual(receipt.samples_applied, 0)
        self.assertEqual(receipt.step_before, 0)
        self.assertEqual(receipt.step_after, 0)
        self.assertFalse(receipt.was_clipped)


if __name__ == "__main__":
    unittest.main()
