"""Unit tests for rig_load_scaler shifted-center moments and edge-case guards."""

from __future__ import annotations

import math
import unittest

from truss_rig_align.hoist_grid_intake import ActiveHoistRecord
from truss_rig_align.rig_load_scaler import RigLoadScalerService, RigScalingConfig


class TestRigLoadScaler(unittest.TestCase):
    """Verify cancellation resistance, parallel merge equivalence, and zero-variance guards."""

    def setUp(self) -> None:
        self.scaler = RigLoadScalerService(RigScalingConfig(rule_version=1))

    def _rec(self, cid: str, span: str, load: float, moment: float, cap: float = 120.0) -> ActiveHoistRecord:
        return ActiveHoistRecord(
            candidate_id=cid,
            span_id=span,
            hoist_point_id="HP-01",
            event_ts=1730000000.0,
            dead_load_kn=load,
            bending_moment_knm=moment,
            eccentricity_ratio=0.05,
            rigging_fit_score=0.80,
            rated_capacity_kn=cap,
            shard_id="shard-0",
        )

    def test_large_offset_baseline_avoids_catastrophic_cancellation(self) -> None:
        offset = 1_000_000_000.0
        deltas = [1.0, 2.0, 3.0, 4.0, 5.0]
        records = [
            self._rec(f"C-{i}", "SPAN-HIGH", offset + d, 10.0 + d, cap=offset * 1.5)
            for i, d in enumerate(deltas)
        ]
        res = self.scaler.scale_records(records)
        st = res.span_stats["SPAN-HIGH"]
        self.assertAlmostEqual(st.variance_load, 2.0, places=12)
        self.assertAlmostEqual(st.std_load_kn, math.sqrt(2.0), places=12)
        self.assertFalse(st.zero_variance_load)
        z_loads = [c.z_load for c in res.candidates]
        self.assertAlmostEqual(z_loads[0], -2.0 / math.sqrt(2.0), places=12)
        self.assertAlmostEqual(z_loads[2], 0.0, places=12)
        self.assertAlmostEqual(z_loads[4], 2.0 / math.sqrt(2.0), places=12)

    def test_zero_variance_span_returns_zero_zscore_without_nan(self) -> None:
        records = [
            self._rec("C-1", "SPAN-FLAT", 50.0, 12.0),
            self._rec("C-2", "SPAN-FLAT", 50.0, 12.0),
            self._rec("C-3", "SPAN-FLAT", 50.0, 12.0),
        ]
        res = self.scaler.scale_records(records)
        st = res.span_stats["SPAN-FLAT"]
        self.assertTrue(st.zero_variance_load)
        self.assertTrue(st.zero_variance_moment)
        self.assertEqual(st.std_load_kn, 0.0)
        for cand in res.candidates:
            self.assertEqual(cand.z_load, 0.0)
            self.assertEqual(cand.z_moment, 0.0)

    def test_empty_span_bucket_handled_gracefully(self) -> None:
        records = [self._rec("C-1", "SPAN-LIVE", 48.0, 14.0)]
        res = self.scaler.scale_records(records, known_spans=("SPAN-LIVE", "SPAN-EMPTY"))
        self.assertEqual(res.empty_span_ids, ("SPAN-EMPTY",))
        empty_st = res.span_stats["SPAN-EMPTY"]
        self.assertEqual(empty_st.active_count, 0)
        self.assertTrue(empty_st.zero_variance_load)

    def test_parallel_merge_span_stats_matches_full_batch_exactly(self) -> None:
        offset = 10_000_000.0
        records = [
            self._rec(f"C-{i:02d}", "SPAN-A", offset + i * 1.25, 20.0 + i * 0.75, cap=offset * 1.4)
            for i in range(10)
        ]
        full_stats, _ = self.scaler.compute_span_stats(records)
        left_stats, _ = self.scaler.compute_span_stats(records[:4])
        right_stats, _ = self.scaler.compute_span_stats(records[4:])
        merged = self.scaler.merge_span_stats(left_stats["SPAN-A"], right_stats["SPAN-A"])

        self.assertEqual(merged.active_count, full_stats["SPAN-A"].active_count)
        self.assertAlmostEqual(merged.mean_load_kn, full_stats["SPAN-A"].mean_load_kn, places=12)
        self.assertAlmostEqual(merged.variance_load, full_stats["SPAN-A"].variance_load, places=12)
        self.assertAlmostEqual(merged.variance_moment, full_stats["SPAN-A"].variance_moment, places=12)

    def test_merge_rejects_mismatched_span_or_rule_version(self) -> None:
        s1, _ = self.scaler.compute_span_stats([self._rec("C-1", "SPAN-A", 40.0, 10.0)])
        s2, _ = self.scaler.compute_span_stats([self._rec("C-2", "SPAN-B", 45.0, 12.0)])
        with self.assertRaises(ValueError):
            self.scaler.merge_span_stats(s1["SPAN-A"], s2["SPAN-B"])

        self.scaler.sync_config(RigScalingConfig(rule_version=2))
        s3, _ = self.scaler.compute_span_stats([self._rec("C-3", "SPAN-A", 46.0, 13.0)])
        with self.assertRaises(ValueError):
            self.scaler.merge_span_stats(s1["SPAN-A"], s3["SPAN-A"])

    def test_capacity_safety_factor_propagates_to_utilization(self) -> None:
        self.scaler.sync_config(RigScalingConfig(rule_version=3, capacity_safety_factor=1.1))
        res = self.scaler.scale_records([self._rec("C-1", "SPAN-A", 60.0, 10.0, cap=100.0)])
        self.assertEqual(res.rule_version, 3)
        self.assertAlmostEqual(res.candidates[0].utilization_ratio, 0.66, places=12)
        self.assertEqual(res.candidates[0].rule_version, 3)


if __name__ == "__main__":
    unittest.main()
