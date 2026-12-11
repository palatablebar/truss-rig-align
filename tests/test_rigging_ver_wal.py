"""Unit tests for rigging_ver_wal SQLite WAL optimistic locking, idempotency, and rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from truss_rig_align.rigging_ver_wal import (
    IdempotencyConflictError,
    OptimisticLockError,
    RiggingVersionWalStore,
)


class TestRiggingVerWal(unittest.TestCase):
    """Verify WAL durability, optimistic lock rejection, idempotent commits, and rollback."""

    def setUp(self) -> None:
        self.store = RiggingVersionWalStore(db_path=":memory:")

    def tearDown(self) -> None:
        self.store.close()

    def test_initializes_default_active_rule_version_one(self) -> None:
        rule = self.store.get_active_rule()
        self.assertEqual(rule.version, 1)
        self.assertTrue(rule.is_active)
        self.assertAlmostEqual(rule.max_utilization_ratio, 0.85, places=6)

    def test_publish_rule_enforces_optimistic_locking(self) -> None:
        v2 = self.store.publish_rule_version(
            expected_version=1,
            label="concert-heavy-v2",
            max_utilization_ratio=0.80,
            max_eccentricity_ratio=0.20,
            weight_fit=0.50,
            weight_load_balance=0.25,
            weight_moment_margin=0.15,
            weight_eccentricity_penalty=0.10,
        )
        self.assertEqual(v2.version, 2)
        self.assertEqual(self.store.get_active_rule().version, 2)

        with self.assertRaises(OptimisticLockError):
            self.store.publish_rule_version(
                expected_version=1,
                label="stale-writer",
                max_utilization_ratio=0.82,
                max_eccentricity_ratio=0.22,
                weight_fit=0.45,
                weight_load_balance=0.25,
                weight_moment_margin=0.20,
                weight_eccentricity_penalty=0.10,
            )

    def test_batch_commit_idempotent_replay_and_conflict_detection(self) -> None:
        rec1, ckpt1 = self.store.record_batch_commit(
            batch_key="batch-001",
            rule_version=1,
            watermark_ts=1730000100.0,
            active_count=12,
            quarantined_count=1,
            state_digest="digest-abc",
            step=1,
            weights={"weight_fit": 0.45},
            summary={"candidate_count": 12},
        )
        self.assertFalse(rec1.idempotent_replay)

        rec2, ckpt2 = self.store.record_batch_commit(
            batch_key="batch-001",
            rule_version=1,
            watermark_ts=1730000100.0,
            active_count=12,
            quarantined_count=1,
            state_digest="digest-abc",
            step=1,
            weights={"weight_fit": 0.45},
            summary={"candidate_count": 12},
        )
        self.assertTrue(rec2.idempotent_replay)
        self.assertEqual(ckpt1.checkpoint_id, ckpt2.checkpoint_id)

        with self.assertRaises(IdempotencyConflictError):
            self.store.record_batch_commit(
                batch_key="batch-001",
                rule_version=1,
                watermark_ts=1730000100.0,
                active_count=12,
                quarantined_count=1,
                state_digest="digest-DIFFERENT",
                step=2,
                weights={"weight_fit": 0.46},
                summary={"candidate_count": 12},
            )

    def test_rollback_invalidates_higher_version_checkpoints_and_restores_prior(self) -> None:
        _, ckpt_v1 = self.store.record_batch_commit(
            batch_key="b-v1",
            rule_version=1,
            watermark_ts=100.0,
            active_count=5,
            quarantined_count=0,
            state_digest="dig-v1",
            step=1,
            weights={"weight_fit": 0.45},
            summary={},
        )
        self.store.publish_rule_version(
            expected_version=1,
            label="v2",
            max_utilization_ratio=0.75,
            max_eccentricity_ratio=0.18,
            weight_fit=0.5,
            weight_load_balance=0.2,
            weight_moment_margin=0.2,
            weight_eccentricity_penalty=0.1,
        )
        self.store.record_batch_commit(
            batch_key="b-v2",
            rule_version=2,
            watermark_ts=200.0,
            active_count=6,
            quarantined_count=1,
            state_digest="dig-v2",
            step=1,
            weights={"weight_fit": 0.50},
            summary={},
        )

        rb = self.store.rollback_to_version(target_version=1, expected_version=2)
        self.assertEqual(rb.previous_version, 2)
        self.assertEqual(rb.active_rule.version, 1)
        self.assertEqual(rb.invalidated_checkpoints, 1)
        self.assertIsNotNone(rb.restored_checkpoint)
        self.assertEqual(rb.restored_checkpoint.checkpoint_id, ckpt_v1.checkpoint_id)
        self.assertIsNone(self.store.get_latest_checkpoint(rule_version=2))

    def test_retract_batch_marks_status_and_invalidates_checkpoint(self) -> None:
        self.store.record_batch_commit(
            batch_key="b-retract",
            rule_version=1,
            watermark_ts=300.0,
            active_count=4,
            quarantined_count=0,
            state_digest="dig-r",
            step=1,
            weights={"weight_fit": 0.45},
            summary={},
        )
        ret = self.store.retract_batch("b-retract", reason="late_sensor_drift")
        self.assertEqual(ret.status, "retracted")
        self.assertIsNone(self.store.get_latest_checkpoint(rule_version=1))
        events = self.store.list_audit_events(limit=5)
        self.assertEqual(events[0].event_type, "batch_retract")

    def test_file_backed_wal_persists_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "rigging.sqlite3")
            s1 = RiggingVersionWalStore(db_path=db_file)
            s1.publish_rule_version(
                expected_version=1,
                label="persisted-v2",
                max_utilization_ratio=0.79,
                max_eccentricity_ratio=0.21,
                weight_fit=0.48,
                weight_load_balance=0.22,
                weight_moment_margin=0.20,
                weight_eccentricity_penalty=0.10,
            )
            s1.close()

            s2 = RiggingVersionWalStore(db_path=db_file)
            try:
                self.assertEqual(s2.get_active_rule().version, 2)
                self.assertEqual(s2.get_active_rule().label, "persisted-v2")
            finally:
                s2.close()


if __name__ == "__main__":
    unittest.main()
