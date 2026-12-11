"""SQLite WAL store managing rigging_rules, hoist_commits, and rank_checkpoints."""

from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
import threading
import time
from typing import Any, Iterator

from .schemas import (
    AuditEventRecord,
    BatchCommitRecord,
    IdempotencyConflictError,
    OptimisticLockError,
    RankCheckpoint,
    RiggingRuleRecord,
    RollbackResult,
)

_SCHEMA_STMTS = (
    "CREATE TABLE IF NOT EXISTS rigging_rules ("
    "version INTEGER PRIMARY KEY, label TEXT NOT NULL, max_utilization_ratio REAL NOT NULL, "
    "max_eccentricity_ratio REAL NOT NULL, weight_fit REAL NOT NULL, weight_load_balance REAL NOT NULL, "
    "weight_moment_margin REAL NOT NULL, weight_eccentricity_penalty REAL NOT NULL, "
    "is_active INTEGER NOT NULL, created_ts REAL NOT NULL)",
    "CREATE TABLE IF NOT EXISTS hoist_commits ("
    "batch_key TEXT PRIMARY KEY, rule_version INTEGER NOT NULL, watermark_ts REAL NOT NULL, "
    "active_count INTEGER NOT NULL, quarantined_count INTEGER NOT NULL, state_digest TEXT NOT NULL, "
    "status TEXT NOT NULL, created_ts REAL NOT NULL)",
    "CREATE TABLE IF NOT EXISTS rank_checkpoints ("
    "checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, rule_version INTEGER NOT NULL, "
    "batch_key TEXT NOT NULL, step INTEGER NOT NULL, weights_json TEXT NOT NULL, "
    "summary_json TEXT NOT NULL, digest TEXT NOT NULL, is_valid INTEGER NOT NULL, created_ts REAL NOT NULL)",
    "CREATE TABLE IF NOT EXISTS wal_audit_log ("
    "event_id INTEGER PRIMARY KEY AUTOINCREMENT, event_type TEXT NOT NULL, rule_version INTEGER NOT NULL, "
    "batch_key TEXT NOT NULL, detail_json TEXT NOT NULL, created_ts REAL NOT NULL)",
)

_INSERT_RULE_SQL = (
    "INSERT INTO rigging_rules (version, label, max_utilization_ratio, max_eccentricity_ratio, "
    "weight_fit, weight_load_balance, weight_moment_margin, weight_eccentricity_penalty, is_active, created_ts) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)"
)


class RiggingVersionWalStore:
    """Transactional SQLite WAL store with optimistic locking, idempotency, and rollback."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, timeout=5.0, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.execute("PRAGMA foreign_keys=ON")
        self._init_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def _immediate_tx(self) -> Iterator[sqlite3.Cursor]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                yield cur
                self._conn.execute("COMMIT")
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def _init_schema(self) -> None:
        with self._immediate_tx() as cur:
            for stmt in _SCHEMA_STMTS:
                cur.execute(stmt)
            if cur.execute("SELECT COUNT(*) AS cnt FROM rigging_rules").fetchone()["cnt"] == 0:
                now = time.time()
                cur.execute(_INSERT_RULE_SQL, (1, "baseline-truss-v1", 0.85, 0.25, 0.45, 0.25, 0.20, 0.10, now))
                self._append_audit(cur, "init_rule", 1, "", {"label": "baseline-truss-v1"}, now)

    @staticmethod
    def _row_to_rule(r: sqlite3.Row) -> RiggingRuleRecord:
        return RiggingRuleRecord(
            version=int(r["version"]), label=str(r["label"]),
            max_utilization_ratio=float(r["max_utilization_ratio"]),
            max_eccentricity_ratio=float(r["max_eccentricity_ratio"]),
            weight_fit=float(r["weight_fit"]), weight_load_balance=float(r["weight_load_balance"]),
            weight_moment_margin=float(r["weight_moment_margin"]),
            weight_eccentricity_penalty=float(r["weight_eccentricity_penalty"]),
            is_active=bool(r["is_active"]), created_ts=float(r["created_ts"]),
        )

    @staticmethod
    def _row_to_checkpoint(r: sqlite3.Row) -> RankCheckpoint:
        return RankCheckpoint(
            checkpoint_id=int(r["checkpoint_id"]), rule_version=int(r["rule_version"]),
            batch_key=str(r["batch_key"]), step=int(r["step"]),
            weights=json.loads(r["weights_json"]), summary=json.loads(r["summary_json"]),
            digest=str(r["digest"]), is_valid=bool(r["is_valid"]), created_ts=float(r["created_ts"]),
        )

    @staticmethod
    def _append_audit(
        cur: sqlite3.Cursor, event_type: str, rule_version: int, batch_key: str, detail: dict[str, Any], ts: float
    ) -> None:
        cur.execute(
            "INSERT INTO wal_audit_log (event_type, rule_version, batch_key, detail_json, created_ts) VALUES (?, ?, ?, ?, ?)",
            (event_type, rule_version, batch_key, json.dumps(detail, sort_keys=True), ts),
        )

    def get_active_rule(self) -> RiggingRuleRecord:
        with self._lock:
            row = self._conn.execute("SELECT * FROM rigging_rules WHERE is_active = 1 ORDER BY version DESC LIMIT 1").fetchone()
            if row is None:
                raise RuntimeError("No active rigging rule found in WAL store")
            return self._row_to_rule(row)

    def publish_rule_version(
        self, expected_version: int, label: str, max_utilization_ratio: float, max_eccentricity_ratio: float,
        weight_fit: float, weight_load_balance: float, weight_moment_margin: float, weight_eccentricity_penalty: float,
    ) -> RiggingRuleRecord:
        """Atomically publish a new active rule version using optimistic locking."""
        now = time.time()
        with self._immediate_tx() as cur:
            active = cur.execute("SELECT version FROM rigging_rules WHERE is_active = 1 LIMIT 1").fetchone()
            current_ver = int(active["version"]) if active else 0
            if current_ver != expected_version:
                raise OptimisticLockError(f"Expected active rule version {expected_version}, found {current_ver}")
            next_version = int(cur.execute("SELECT MAX(version) AS mv FROM rigging_rules").fetchone()["mv"] or 0) + 1
            cur.execute("UPDATE rigging_rules SET is_active = 0 WHERE is_active = 1")
            cur.execute(
                _INSERT_RULE_SQL,
                (next_version, label, max_utilization_ratio, max_eccentricity_ratio,
                 weight_fit, weight_load_balance, weight_moment_margin, weight_eccentricity_penalty, now),
            )
            self._append_audit(cur, "publish_rule", next_version, "", {"previous_version": current_ver, "label": label}, now)
            return self._row_to_rule(cur.execute("SELECT * FROM rigging_rules WHERE version = ?", (next_version,)).fetchone())

    def record_batch_commit(
        self, batch_key: str, rule_version: int, watermark_ts: float, active_count: int, quarantined_count: int,
        state_digest: str, step: int, weights: dict[str, float], summary: dict[str, Any],
    ) -> tuple[BatchCommitRecord, RankCheckpoint]:
        """Persist batch commit and checkpoint idempotently inside BEGIN IMMEDIATE."""
        now = time.time()
        with self._immediate_tx() as cur:
            active = cur.execute("SELECT version FROM rigging_rules WHERE is_active = 1 LIMIT 1").fetchone()
            found = int(active["version"]) if active else -1
            if found != rule_version:
                raise OptimisticLockError(f"Commit version {rule_version} does not match active version {found}")
            existing = cur.execute("SELECT * FROM hoist_commits WHERE batch_key = ?", (batch_key,)).fetchone()
            if existing is not None:
                if str(existing["state_digest"]) != state_digest:
                    raise IdempotencyConflictError(f"Batch key '{batch_key}' already committed with different digest")
                ckpt_row = cur.execute(
                    "SELECT * FROM rank_checkpoints WHERE batch_key = ? ORDER BY checkpoint_id DESC LIMIT 1", (batch_key,)
                ).fetchone()
                receipt = BatchCommitRecord(
                    batch_key=str(existing["batch_key"]), rule_version=int(existing["rule_version"]),
                    watermark_ts=float(existing["watermark_ts"]), active_count=int(existing["active_count"]),
                    quarantined_count=int(existing["quarantined_count"]), state_digest=str(existing["state_digest"]),
                    status=str(existing["status"]), idempotent_replay=True, created_ts=float(existing["created_ts"]),
                )
                return receipt, self._row_to_checkpoint(ckpt_row)

            cur.execute(
                "INSERT INTO hoist_commits (batch_key, rule_version, watermark_ts, active_count, quarantined_count, "
                "state_digest, status, created_ts) VALUES (?, ?, ?, ?, ?, ?, 'committed', ?)",
                (batch_key, rule_version, watermark_ts, active_count, quarantined_count, state_digest, now),
            )
            cur.execute(
                "INSERT INTO rank_checkpoints (rule_version, batch_key, step, weights_json, summary_json, digest, "
                "is_valid, created_ts) VALUES (?, ?, ?, ?, ?, ?, 1, ?)",
                (rule_version, batch_key, step, json.dumps(weights, sort_keys=True),
                 json.dumps(summary, sort_keys=True), state_digest, now),
            )
            ckpt_id = int(cur.lastrowid)
            self._append_audit(
                cur, "batch_commit", rule_version, batch_key,
                {"active_count": active_count, "quarantined_count": quarantined_count, "digest": state_digest}, now,
            )
            ckpt_row = cur.execute("SELECT * FROM rank_checkpoints WHERE checkpoint_id = ?", (ckpt_id,)).fetchone()
            receipt = BatchCommitRecord(
                batch_key=batch_key, rule_version=rule_version, watermark_ts=watermark_ts,
                active_count=active_count, quarantined_count=quarantined_count, state_digest=state_digest,
                status="committed", idempotent_replay=False, created_ts=now,
            )
            return receipt, self._row_to_checkpoint(ckpt_row)

    def retract_batch(self, batch_key: str, reason: str) -> BatchCommitRecord:
        """Mark a previously committed batch retracted for late-shard correction."""
        now = time.time()
        with self._immediate_tx() as cur:
            row = cur.execute("SELECT * FROM hoist_commits WHERE batch_key = ?", (batch_key,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown batch_key '{batch_key}'")
            cur.execute("UPDATE hoist_commits SET status = 'retracted' WHERE batch_key = ?", (batch_key,))
            cur.execute("UPDATE rank_checkpoints SET is_valid = 0 WHERE batch_key = ?", (batch_key,))
            self._append_audit(cur, "batch_retract", int(row["rule_version"]), batch_key, {"reason": reason}, now)
            return BatchCommitRecord(
                batch_key=str(row["batch_key"]), rule_version=int(row["rule_version"]),
                watermark_ts=float(row["watermark_ts"]), active_count=int(row["active_count"]),
                quarantined_count=int(row["quarantined_count"]), state_digest=str(row["state_digest"]),
                status="retracted", idempotent_replay=False, created_ts=float(row["created_ts"]),
            )

    def rollback_to_version(self, target_version: int, expected_version: int) -> RollbackResult:
        """Roll back active rule to target_version and invalidate higher-version checkpoints."""
        now = time.time()
        with self._immediate_tx() as cur:
            active = cur.execute("SELECT version FROM rigging_rules WHERE is_active = 1 LIMIT 1").fetchone()
            current_ver = int(active["version"]) if active else 0
            if current_ver != expected_version:
                raise OptimisticLockError(f"Rollback expected active version {expected_version}, found {current_ver}")
            if cur.execute("SELECT 1 FROM rigging_rules WHERE version = ?", (target_version,)).fetchone() is None:
                raise KeyError(f"Target rule version {target_version} does not exist")
            cur.execute("UPDATE rigging_rules SET is_active = 0 WHERE is_active = 1")
            cur.execute("UPDATE rigging_rules SET is_active = 1 WHERE version = ?", (target_version,))
            inv = cur.execute(
                "UPDATE rank_checkpoints SET is_valid = 0 WHERE rule_version > ? AND is_valid = 1", (target_version,)
            )
            invalidated_count = int(inv.rowcount)
            restored_row = cur.execute(
                "SELECT * FROM rank_checkpoints WHERE rule_version = ? AND is_valid = 1 ORDER BY checkpoint_id DESC LIMIT 1",
                (target_version,),
            ).fetchone()
            self._append_audit(
                cur, "rollback_rule", target_version, "",
                {"previous_version": current_ver, "invalidated_checkpoints": invalidated_count}, now,
            )
            target_row = cur.execute("SELECT * FROM rigging_rules WHERE version = ?", (target_version,)).fetchone()
            return RollbackResult(
                previous_version=current_ver, active_rule=self._row_to_rule(target_row),
                invalidated_checkpoints=invalidated_count,
                restored_checkpoint=self._row_to_checkpoint(restored_row) if restored_row else None,
            )

    def get_latest_checkpoint(self, rule_version: int | None = None) -> RankCheckpoint | None:
        with self._lock:
            if rule_version is None:
                row = self._conn.execute(
                    "SELECT * FROM rank_checkpoints WHERE is_valid = 1 ORDER BY checkpoint_id DESC LIMIT 1"
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT * FROM rank_checkpoints WHERE rule_version = ? AND is_valid = 1 ORDER BY checkpoint_id DESC LIMIT 1",
                    (rule_version,),
                ).fetchone()
            return self._row_to_checkpoint(row) if row is not None else None

    def list_audit_events(self, limit: int = 50) -> list[AuditEventRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM wal_audit_log ORDER BY event_id DESC LIMIT ?", (max(1, limit),)).fetchall()
            return [
                AuditEventRecord(
                    event_id=int(r["event_id"]), event_type=str(r["event_type"]),
                    rule_version=int(r["rule_version"]), batch_key=str(r["batch_key"]),
                    detail=json.loads(r["detail_json"]), created_ts=float(r["created_ts"]),
                )
                for r in rows
            ]
