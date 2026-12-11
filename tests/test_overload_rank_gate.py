"""Unit tests for overload_rank_gate quarantine logic and overflow-safe weights."""

from __future__ import annotations

import math
import unittest

from truss_rig_align.overload_rank_gate import (
    GateStatus,
    OverloadGateConfig,
    OverloadRankGateService,
)
from truss_rig_align.span_rank_reducer import RankedCandidate


class TestOverloadRankGate(unittest.TestCase):
    """Verify overload/eccentric/drift quarantine and overflow-safe normalization."""

    def setUp(self) -> None:
        self.gate = OverloadRankGateService(
            OverloadGateConfig(
                rule_version=1,
                max_utilization_ratio=0.85,
                max_eccentricity_ratio=0.25,
                drift_z_threshold=3.5,
                temperature=1.0,
            )
        )

    def _cand(
        self,
        cid: str,
        score: float = 0.5,
        util: float = 0.60,
        ecc: float = 0.08,
        z_load: float = 0.2,
        z_moment: float = 0.1,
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
            base_fit_score=0.8,
            rule_version=rule_version,
        )

    def test_extreme_positive_and_negative_scores_avoid_overflow_and_underflow(self) -> None:
        huge_pos = [self._cand("C-1", score=100000.0), self._cand("C-2", score=99999.0)]
        rep_pos = self.gate.evaluate_candidates(huge_pos)
        self.assertAlmostEqual(rep_pos.weight_sum, 1.0, places=12)
        for item in rep_pos.approved:
            self.assertTrue(math.isfinite(item.selection_weight))
            self.assertGreater(item.selection_weight, 0.0)

        huge_neg = [self._cand("C-3", score=-100000.0), self._cand("C-4", score=-100001.0)]
        rep_neg = self.gate.evaluate_candidates(huge_neg)
        self.assertAlmostEqual(rep_neg.weight_sum, 1.0, places=12)
        self.assertAlmostEqual(
            rep_pos.approved[0].selection_weight,
            rep_neg.approved[0].selection_weight,
            places=12,
        )

    def test_quarantines_overload_eccentric_and_drift_candidates_with_zero_weight(self) -> None:
        items = [
            self._cand("C-SAFE-1", score=0.9),
            self._cand("C-SAFE-2", score=0.4),
            self._cand("C-OVER", score=2.0, util=0.92),
            self._cand("C-ECC", score=2.0, ecc=0.31),
            self._cand("C-DRIFT", score=2.0, z_load=4.2),
        ]
        rep = self.gate.evaluate_candidates(items)
        self.assertEqual(rep.approved_count, 2)
        self.assertEqual(rep.quarantined_count, 3)
        self.assertTrue(rep.drift_alert)
        self.assertAlmostEqual(rep.weight_sum, 1.0, places=12)
        status_by_id = {c.candidate_id: c.status for c in rep.quarantined}
        self.assertEqual(status_by_id["C-OVER"], GateStatus.QUARANTINED_OVERLOAD)
        self.assertEqual(status_by_id["C-ECC"], GateStatus.QUARANTINED_ECCENTRIC)
        self.assertEqual(status_by_id["C-DRIFT"], GateStatus.QUARANTINED_DRIFT)
        for q in rep.quarantined:
            self.assertEqual(q.selection_weight, 0.0)

    def test_all_quarantined_batch_returns_empty_approved_and_zero_weight_sum(self) -> None:
        items = [self._cand("C-OVER-1", util=0.99), self._cand("C-OVER-2", util=0.95)]
        rep = self.gate.evaluate_candidates(items)
        self.assertEqual(rep.approved_count, 0)
        self.assertEqual(rep.quarantined_count, 2)
        self.assertEqual(rep.weight_sum, 0.0)

    def test_order_invariance_of_normalized_weights(self) -> None:
        items = [
            self._cand("C-A", score=1.2),
            self._cand("C-B", score=0.8),
            self._cand("C-C", score=0.3),
            self._cand("C-D", score=-0.4),
        ]
        rep_fwd = self.gate.evaluate_candidates(items)
        rep_rev = self.gate.evaluate_candidates(list(reversed(items)))
        self.assertEqual(
            [(c.candidate_id, c.selection_weight) for c in rep_fwd.approved],
            [(c.candidate_id, c.selection_weight) for c in rep_rev.approved],
        )

    def test_rejects_mismatched_rule_version_candidate(self) -> None:
        with self.assertRaises(ValueError):
            self.gate.evaluate_candidates([self._cand("C-V2", rule_version=2)])

    def test_compute_safe_weights_handles_empty_and_sharp_temperature(self) -> None:
        self.assertEqual(self.gate.compute_safe_weights([]), ())
        sharp = self.gate.compute_safe_weights([10.0, 0.0, -10.0], temperature=0.01)
        self.assertAlmostEqual(sum(sharp), 1.0, places=12)
        self.assertAlmostEqual(sharp[0], 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
