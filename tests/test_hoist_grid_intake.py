"""Unit tests for hoist_grid_intake causal watermark, slot masking, and canonical ordering."""

from __future__ import annotations

import math
import unittest

from truss_rig_align.hoist_grid_intake import (
    HoistCandidate,
    HoistGridIntakeService,
    IntakePolicy,
    SlotStatus,
)


class TestHoistGridIntake(unittest.TestCase):
    """Verify intake watermark gating, padding isolation, and deterministic sorting."""

    def setUp(self) -> None:
        self.svc = HoistGridIntakeService()
        self.watermark = 1730001000.0
        self.policy = IntakePolicy(watermark_ts=self.watermark, late_grace_sec=120.0)

    def _cand(self, cid: str, **overrides: object) -> HoistCandidate:
        base = {
            "candidate_id": cid,
            "span_id": "SPAN-A",
            "hoist_point_id": "HP-01",
            "event_ts": self.watermark - 10.0,
            "dead_load_kn": 55.0,
            "bending_moment_knm": 18.0,
            "eccentricity_ratio": 0.08,
            "rigging_fit_score": 0.85,
            "rated_capacity_kn": 120.0,
            "slot_status": SlotStatus.ACTIVE,
            "is_padding": False,
            "shard_id": "shard-0",
        }
        base.update(overrides)
        return HoistCandidate(**base)

    def test_masks_padding_and_maintenance_lockout_slots(self) -> None:
        items = [
            self._cand("C-OK"),
            self._cand("C-PAD", is_padding=True, dead_load_kn=99999.0),
            self._cand("C-LOCK", slot_status=SlotStatus.MAINTENANCE_LOCKOUT, dead_load_kn=88888.0),
            self._cand("C-STATPAD", slot_status=SlotStatus.PADDING),
        ]
        res = self.svc.ingest_batch(items, self.policy)
        self.assertEqual(res.active_count, 1)
        self.assertEqual(res.active_records[0].candidate_id, "C-OK")
        self.assertEqual(res.masked_ids, ("C-LOCK", "C-PAD", "C-STATPAD"))

    def test_masks_missing_sentinel_and_non_finite_values(self) -> None:
        items = [
            self._cand("C-VALID"),
            self._cand("C-SENTINEL", dead_load_kn=-9999.0),
            self._cand("C-NAN", bending_moment_knm=math.nan),
            self._cand("C-INF", rigging_fit_score=math.inf),
            self._cand("C-ZERO-CAP", rated_capacity_kn=0.0),
        ]
        res = self.svc.ingest_batch(items, self.policy)
        self.assertEqual([r.candidate_id for r in res.active_records], ["C-VALID"])
        self.assertEqual(res.masked_count, 4)

    def test_causal_watermark_blocks_future_records(self) -> None:
        items = [
            self._cand("C-PAST", event_ts=self.watermark - 1.0),
            self._cand("C-EXACT", event_ts=self.watermark),
            self._cand("C-FUTURE", event_ts=self.watermark + 0.001),
        ]
        res = self.svc.ingest_batch(items, self.policy)
        self.assertEqual([r.candidate_id for r in res.active_records], ["C-EXACT", "C-PAST"])
        self.assertEqual(res.future_leaked_ids, ("C-FUTURE",))

    def test_flags_late_arrivals_beyond_grace_window(self) -> None:
        items = [
            self._cand("C-RECENT", event_ts=self.watermark - 30.0),
            self._cand("C-LATE", event_ts=self.watermark - 240.0),
        ]
        res = self.svc.ingest_batch(items, self.policy)
        self.assertEqual(res.late_arrival_ids, ("C-LATE",))
        late_map = {r.candidate_id: r.is_late_arrival for r in res.active_records}
        self.assertFalse(late_map["C-RECENT"])
        self.assertTrue(late_map["C-LATE"])

    def test_canonical_sorting_is_order_invariant(self) -> None:
        items = [
            self._cand("C-03", span_id="SPAN-B"),
            self._cand("C-01", span_id="SPAN-A"),
            self._cand("C-02", span_id="SPAN-A"),
            self._cand("C-01", span_id="SPAN-B"),
        ]
        res_fwd = self.svc.ingest_batch(items, self.policy)
        res_rev = self.svc.ingest_batch(list(reversed(items)), self.policy)
        self.assertEqual(res_fwd.active_records, res_rev.active_records)
        self.assertEqual(
            [(r.span_id, r.candidate_id) for r in res_fwd.active_records],
            [("SPAN-A", "C-01"), ("SPAN-A", "C-02"), ("SPAN-B", "C-01"), ("SPAN-B", "C-03")],
        )

    def test_deduplicates_same_candidate_keeping_latest_timestamp(self) -> None:
        items = [
            self._cand("C-DUP", event_ts=self.watermark - 50.0, dead_load_kn=40.0),
            self._cand("C-DUP", event_ts=self.watermark - 5.0, dead_load_kn=62.5),
        ]
        res = self.svc.ingest_batch(items, self.policy)
        self.assertEqual(res.active_count, 1)
        self.assertEqual(res.active_records[0].dead_load_kn, 62.5)
        self.assertEqual(res.duplicate_dropped_ids, ("C-DUP",))

    def test_partition_by_shard_and_inject_padding_helpers(self) -> None:
        base = [self._cand(f"C-{i:02d}") for i in range(6)]
        padded = self.svc.inject_padding_slots(base, pad_count=4, watermark_ts=self.watermark)
        self.assertEqual(len(padded), 10)
        ingested = self.svc.ingest_batch(padded, self.policy)
        self.assertEqual(ingested.active_count, 6)
        self.assertEqual(ingested.masked_count, 4)
        shards = self.svc.partition_by_shard(ingested.active_records, shard_count=3)
        self.assertEqual(sum(len(s) for s in shards), 6)
        with self.assertRaises(ValueError):
            self.svc.partition_by_shard(ingested.active_records, shard_count=0)


if __name__ == "__main__":
    unittest.main()
