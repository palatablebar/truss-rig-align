"""Regression tests for retransmit idempotency, batch retraction, restart recovery, and publish budgets."""

from __future__ import annotations

import threading
from pathlib import Path
import tempfile
import unittest

from truss_rig_align.rigging_ver_wal import IdempotencyConflictError, RiggingVersionWalStore
from truss_rig_align.truss_parity_probe import TrussParityProbeService
from truss_rig_align.workflow import BoardPublishPolicy, RiggingAlignmentWorkflow


class TestRetransmitRetractRecovery(unittest.TestCase):
    """Guarantee recommendation/weight stability under replay, recall, and restart."""

    @classmethod
    def setUpClass(cls) -> None:
        probe = TrussParityProbeService()
        cls.watermark = 1730000000.0
        cls.batch_a = probe.build_synthetic_candidates(count=18, seed=11, watermark_ts=cls.watermark)
        cls.batch_b = probe.build_synthetic_candidates(count=14, seed=22, watermark_ts=cls.watermark)
        cls.batch_c = probe.build_synthetic_candidates(count=9, seed=33, watermark_ts=cls.watermark)

    def _wf(self, **policy: object) -> RiggingAlignmentWorkflow:
        return RiggingAlignmentWorkflow(
            db_path=":memory:", publish_policy=BoardPublishPolicy(**policy)
        )

    def test_retransmit_same_batch_keeps_ranking_and_weights(self) -> None:
        wf = self._wf()
        try:
            wf.submit_batch("A", self.batch_a, self.watermark)
            first = wf.get_state()
            replay = wf.submit_batch("A", self.batch_a, self.watermark)
            second = wf.get_state()

            self.assertTrue(replay["idempotent_replay"])
            self.assertEqual(first["weights"], second["weights"])
            self.assertEqual(first["live_board"], second["live_board"])
            self.assertEqual(first["live_accumulator"]["digest"], second["live_accumulator"]["digest"])
        finally:
            wf.close()

    def test_retransmit_with_reordered_candidates_is_still_a_replay(self) -> None:
        wf = self._wf()
        try:
            wf.submit_batch("A", self.batch_a, self.watermark)
            first = wf.get_state()
            replay = wf.submit_batch("A", list(reversed(self.batch_a)), self.watermark)
            second = wf.get_state()

            self.assertTrue(replay["idempotent_replay"])
            self.assertEqual(first["live_board"], second["live_board"])
            self.assertEqual(first["weights"], second["weights"])
        finally:
            wf.close()

    def test_conflicting_retransmit_rejected_without_state_mutation(self) -> None:
        wf = self._wf()
        try:
            wf.submit_batch("A", self.batch_a, self.watermark)
            before = wf.get_state()
            with self.assertRaises(IdempotencyConflictError):
                wf.submit_batch("A", self.batch_a[:5], self.watermark)
            after = wf.get_state()
            self.assertEqual(before["weights"], after["weights"])
            self.assertEqual(before["live_board"], after["live_board"])
        finally:
            wf.close()

    def test_retract_by_batch_key_matches_never_received_state(self) -> None:
        wf = self._wf()
        reference = self._wf()
        try:
            wf.submit_batch("A", self.batch_a, self.watermark)
            wf.submit_batch("B", self.batch_b, self.watermark)
            reference.submit_batch("B", self.batch_b, self.watermark)

            result = wf.retract_candidates("A")
            after = wf.get_state()
            expected = reference.get_state()

            self.assertEqual(result["status"], "retracted")
            self.assertTrue(result["fully_retracted"])
            self.assertEqual(after["live_board"], expected["live_board"])
            self.assertEqual(
                after["live_accumulator"]["sum_aligned_score"],
                expected["live_accumulator"]["sum_aligned_score"],
            )
            self.assertEqual(after["live_accumulator"]["digest"], expected["live_accumulator"]["digest"])
        finally:
            wf.close()
            reference.close()

    def test_retransmit_after_retraction_stays_withdrawn(self) -> None:
        wf = self._wf()
        empty = self._wf()
        try:
            wf.submit_batch("A", self.batch_a, self.watermark)
            wf.retract_candidates("A")

            replay = wf.submit_batch("A", self.batch_a, self.watermark)
            after = wf.get_state()

            self.assertTrue(replay["replayed_after_retraction"])
            self.assertEqual(after["live_board"], empty.get_state()["live_board"])
            self.assertEqual(after["live_board"]["candidate_count"], 0)
        finally:
            wf.close()
            empty.close()

    def test_early_recall_tombstone_blocks_late_arrival(self) -> None:
        wf = self._wf()
        reference = self._wf()
        try:
            reference.submit_batch("B", self.batch_b, self.watermark)
            wf.submit_batch("B", self.batch_b, self.watermark)
            wf.retract_candidates("FAULT-NOT-YET-ARRIVED", reason="fault_batch_recall")
            self.assertEqual(wf.get_state()["pending_fault_retractions"], 1)

            wf.submit_batch("FAULT-NOT-YET-ARRIVED", self.batch_c, self.watermark)
            after = wf.get_state()

            self.assertEqual(after["live_board"], reference.get_state()["live_board"])
            self.assertEqual(after["pending_fault_retractions"], 0)
        finally:
            wf.close()
            reference.close()

    def test_concurrent_identical_retransmits_apply_once(self) -> None:
        wf = self._wf()
        try:
            barrier = threading.Barrier(4)
            results: list[dict] = []
            errors: list[BaseException] = []

            def send() -> None:
                try:
                    barrier.wait()
                    results.append(wf.submit_batch("A", self.batch_a, self.watermark))
                except BaseException as exc:  # pragma: no cover - failure path
                    errors.append(exc)

            threads = [threading.Thread(target=send) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10)

            self.assertEqual(errors, [])
            self.assertEqual(len(results), 4)
            self.assertEqual(sum(1 for r in results if not r["idempotent_replay"]), 1)
            state = wf.get_state()
            self.assertEqual(state["weights"]["step"], 1)
            self.assertEqual(state["live_board"]["candidate_count"], results[0]["ranking"]["candidate_count"])
        finally:
            wf.close()

    def test_restart_restores_retracted_board_and_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "rigging.sqlite3")
            wf = RiggingAlignmentWorkflow(db_path=db_file)
            wf.submit_batch("B1", self.batch_a, self.watermark)
            wf.submit_batch("B2", self.batch_b, self.watermark)
            wf.retract_candidates("B2")
            before = wf.get_state()
            wf.close()

            reopened = RiggingAlignmentWorkflow(db_path=db_file)
            try:
                after = reopened.get_state()
                self.assertEqual(after["live_board"], before["live_board"])
                self.assertEqual(after["live_accumulator"]["digest"], before["live_accumulator"]["digest"])
                self.assertEqual(after["weights"], before["weights"])
                # A further retransmission after restart still must not re-enter the board.
                replay = reopened.submit_batch("B2", self.batch_b, self.watermark)
                self.assertTrue(replay["replayed_after_retraction"])
                self.assertEqual(reopened.get_state()["live_board"], before["live_board"])
            finally:
                reopened.close()

    def test_tight_latency_budget_defers_publication_and_records_evidence(self) -> None:
        wf = self._wf(latency_budget_ms=-1.0)
        try:
            res = wf.submit_batch("A", self.batch_a, self.watermark)
            state = wf.get_state()
            self.assertEqual(res["board"]["decision"], "defer")
            self.assertIn("latency_budget_exceeded", res["board"]["reason"])
            self.assertEqual(state["latest_publication"]["decision"], "defer")
            self.assertTrue(state["latest_publication"]["metrics"]["replay"] is False)
            self.assertEqual(state["live_board"]["candidate_count"], res["ranking"]["candidate_count"])
        finally:
            wf.close()

    def test_live_memory_budget_defers_publication(self) -> None:
        wf = self._wf(max_live_candidates=5)
        try:
            res = wf.submit_batch("A", self.batch_a, self.watermark)
            self.assertEqual(res["board"]["decision"], "defer")
            self.assertIn("live_candidate_budget_exceeded", res["board"]["reason"])
        finally:
            wf.close()

    def test_publish_held_until_fault_retractions_reconciled(self) -> None:
        wf = self._wf()
        try:
            wf.retract_candidates("FAULT-PENDING", reason="fault_batch_recall")
            withheld = wf.submit_batch("A", self.batch_a, self.watermark)
            self.assertEqual(withheld["board"]["decision"], "defer")
            self.assertIn("pending_fault_retractions", withheld["board"]["reason"])

            wf.submit_batch("FAULT-PENDING", self.batch_c, self.watermark)
            recovered = wf.submit_batch("A", self.batch_a, self.watermark)
            self.assertEqual(recovered["board"]["decision"], "publish")
        finally:
            wf.close()

    def test_wal_partial_retraction_keeps_other_candidates(self) -> None:
        wf = self._wf()
        try:
            wf.submit_batch("A", self.batch_a, self.watermark)
            record = wf._wal.get_batch_commit("A")
            self.assertIsNotNone(record)
            victim = record.entries[0]["candidate_id"]
            full = wf.get_state()["live_board"]["candidate_count"]

            result = wf.retract_candidates("A", [victim])
            self.assertEqual(result["retracted_candidate_ids"], [victim])
            self.assertFalse(result["fully_retracted"])
            self.assertEqual(wf.get_state()["live_board"]["candidate_count"], full - 1)
        finally:
            wf.close()

    def test_partial_retraction_of_unknown_batch_is_rejected(self) -> None:
        wf = self._wf()
        try:
            with self.assertRaises(KeyError):
                wf.retract_candidates("NO-SUCH-BATCH", ["CAND-0001"])
            self.assertEqual(wf.get_state()["pending_fault_retractions"], 0)
        finally:
            wf.close()

    def test_legacy_wal_schema_is_migrated_in_place(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "legacy.sqlite3")
            legacy = RiggingVersionWalStore(db_path=db_file)
            legacy.close()
            store = RiggingVersionWalStore(db_path=db_file)
            try:
                rule = store.publish_rule_version(
                    expected_version=1,
                    label="migrated-v2",
                    max_utilization_ratio=0.80,
                    max_eccentricity_ratio=0.20,
                    weight_fit=0.5,
                    weight_load_balance=0.25,
                    weight_moment_margin=0.15,
                    weight_eccentricity_penalty=0.10,
                )
                self.assertEqual(rule.version, 2)
                self.assertEqual(store.count_pending_tombstones(), 0)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
