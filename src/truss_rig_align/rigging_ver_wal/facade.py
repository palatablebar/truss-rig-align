"""SQLite WAL store managing rigging_rules, hoist_commits, and rank_checkpoints."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import json
import sqlite3
import threading
import time
from typing import Any, Iterable, Iterator, Sequence

from .schemas import (
    AuditEventRecord,
    BatchCommitRecord,
    IdempotencyConflictError,
    LiveStateAnchor,
    OptimisticLockError,
    RankCheckpoint,
    RankPublication,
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
    "status TEXT NOT NULL, created_ts REAL NOT NULL, commit_seq INTEGER NOT NULL DEFAULT 0, "
    "epoch INTEGER NOT NULL DEFAULT 1, applied_step INTEGER NOT NULL DEFAULT 1, "
    "fully_retracted INTEGER NOT NULL DEFAULT 0, tombstone INTEGER NOT NULL DEFAULT 0, "
    "resolved INTEGER NOT NULL DEFAULT 0, entries_json TEXT NOT NULL DEFAULT '[]', "
    "retracted_ids_json TEXT NOT NULL DEFAULT '[]', request_digest TEXT NOT NULL DEFAULT '')",
    "CREATE TABLE IF NOT EXISTS rank_checkpoints ("
    "checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, rule_version INTEGER NOT NULL, "
    "batch_key TEXT NOT NULL, step INTEGER NOT NULL, weights_json TEXT NOT NULL, "
    "summary_json TEXT NOT NULL, digest TEXT NOT NULL, is_valid INTEGER NOT NULL, created_ts REAL NOT NULL, "
    "epoch INTEGER NOT NULL DEFAULT 1)",
    "CREATE TABLE IF NOT EXISTS wal_audit_log ("
    "event_id INTEGER PRIMARY KEY AUTOINCREMENT, event_type TEXT NOT NULL, rule_version INTEGER NOT NULL, "
    "batch_key TEXT NOT NULL, detail_json TEXT NOT NULL, created_ts REAL NOT NULL)",
    "CREATE TABLE IF NOT EXISTS wal_meta ("
    "meta_key TEXT PRIMARY KEY, value_json TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS rank_publications ("
    "publication_id INTEGER PRIMARY KEY AUTOINCREMENT, rule_version INTEGER NOT NULL, "
    "decision TEXT NOT NULL, reason TEXT NOT NULL, digest TEXT NOT NULL, candidate_count INTEGER NOT NULL, "
    "metrics_json TEXT NOT NULL, created_ts REAL NOT NULL)",
)

# Columns added after v1; created for legacy databases that pre-date the payload columns.
_MIGRATION_COLUMNS = (
    ("hoist_commits", "commit_seq", "INTEGER NOT NULL DEFAULT 0"),
    ("hoist_commits", "epoch", "INTEGER NOT NULL DEFAULT 1"),
    ("hoist_commits", "applied_step", "INTEGER NOT NULL DEFAULT 1"),
    ("hoist_commits", "fully_retracted", "INTEGER NOT NULL DEFAULT 0"),
    ("hoist_commits", "tombstone", "INTEGER NOT NULL DEFAULT 0"),
    ("hoist_commits", "resolved", "INTEGER NOT NULL DEFAULT 0"),
    ("hoist_commits", "entries_json", "TEXT NOT NULL DEFAULT '[]'"),
    ("hoist_commits", "retracted_ids_json", "TEXT NOT NULL DEFAULT '[]'"),
    ("hoist_commits", "request_digest", "TEXT NOT NULL DEFAULT ''"),
    ("rank_checkpoints", "epoch", "INTEGER NOT NULL DEFAULT 1"),
)

_INSERT_RULE_SQL = (
    "INSERT INTO rigging_rules (version, label, max_utilization_ratio, max_eccentricity_ratio, "
    "weight_fit, weight_load_balance, weight_moment_margin, weight_eccentricity_penalty, is_active, created_ts) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)"
)

_META_EPOCH = "live_epoch"
_META_BASE_WEIGHTS = "live_base_weights"
_META_LIVE_WEIGHTS = "live_weights"
_META_WATERMARK = "live_watermark_ts"


def _rule_weights(rule: RiggingRuleRecord, step: int = 0) -> dict[str, Any]:
    return {
        "weight_fit": rule.weight_fit,
        "weight_load_balance": rule.weight_load_balance,
        "weight_moment_margin": rule.weight_moment_margin,
        "weight_eccentricity_penalty": rule.weight_eccentricity_penalty,
        "step": step,
        "rule_version": rule.version,
    }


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
            for table, column, decl in _MIGRATION_COLUMNS:
                existing = {str(r["name"]) for r in cur.execute(f"PRAGMA table_info({table})").fetchall()}
                if column not in existing:
                    cur.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
            cur.execute("UPDATE hoist_commits SET commit_seq = rowid WHERE commit_seq = 0")
            if cur.execute("SELECT COUNT(*) AS cnt FROM rigging_rules").fetchone()["cnt"] == 0:
                now = time.time()
                cur.execute(_INSERT_RULE_SQL, (1, "baseline-truss-v1", 0.85, 0.25, 0.45, 0.25, 0.20, 0.10, now))
                self._append_audit(cur, "init_rule", 1, "", {"label": "baseline-truss-v1"}, now)
            rule_row = cur.execute("SELECT * FROM rigging_rules WHERE is_active = 1 ORDER BY version DESC LIMIT 1").fetchone()
            if rule_row is not None and self._get_meta(cur, _META_EPOCH) is None:
                weights = _rule_weights(self._row_to_rule(rule_row))
                self._set_meta(cur, _META_EPOCH, 1)
                self._set_meta(cur, _META_BASE_WEIGHTS, weights)
                self._set_meta(cur, _META_LIVE_WEIGHTS, weights)
                self._set_meta(cur, _META_WATERMARK, 0.0)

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
    def _row_to_commit(r: sqlite3.Row) -> BatchCommitRecord:
        return BatchCommitRecord(
            batch_key=str(r["batch_key"]), rule_version=int(r["rule_version"]),
            watermark_ts=float(r["watermark_ts"]), active_count=int(r["active_count"]),
            quarantined_count=int(r["quarantined_count"]), state_digest=str(r["state_digest"]),
            status=str(r["status"]), idempotent_replay=False, created_ts=float(r["created_ts"]),
            epoch=int(r["epoch"]), applied_step=bool(r["applied_step"]),
            fully_retracted=bool(r["fully_retracted"]), tombstone=bool(r["tombstone"]),
            resolved=bool(r["resolved"]), request_digest=str(r["request_digest"]),
            entries=tuple(json.loads(r["entries_json"])),
            retracted_ids=tuple(json.loads(r["retracted_ids_json"])),
        )

    @staticmethod
    def _append_audit(
        cur: sqlite3.Cursor, event_type: str, rule_version: int, batch_key: str, detail: dict[str, Any], ts: float
    ) -> None:
        cur.execute(
            "INSERT INTO wal_audit_log (event_type, rule_version, batch_key, detail_json, created_ts) VALUES (?, ?, ?, ?, ?)",
            (event_type, rule_version, batch_key, json.dumps(detail, sort_keys=True), ts),
        )

    @staticmethod
    def _get_meta(cur: sqlite3.Cursor, key: str) -> Any | None:
        row = cur.execute("SELECT value_json FROM wal_meta WHERE meta_key = ?", (key,)).fetchone()
        return json.loads(row["value_json"]) if row is not None else None

    @staticmethod
    def _set_meta(cur: sqlite3.Cursor, key: str, value: Any) -> None:
        cur.execute(
            "INSERT INTO wal_meta (meta_key, value_json) VALUES (?, ?) "
            "ON CONFLICT(meta_key) DO UPDATE SET value_json = excluded.value_json",
            (key, json.dumps(value, sort_keys=True)),
        )

    @staticmethod
    def _next_seq(cur: sqlite3.Cursor) -> int:
        return int(cur.execute("SELECT COALESCE(MAX(commit_seq), 0) + 1 AS n FROM hoist_commits").fetchone()["n"])

    # ------------------------------------------------------------------ rules

    def get_active_rule(self) -> RiggingRuleRecord:
        with self._lock:
            row = self._conn.execute("SELECT * FROM rigging_rules WHERE is_active = 1 ORDER BY version DESC LIMIT 1").fetchone()
            if row is None:
                raise RuntimeError("No active rigging rule found in WAL store")
            return self._row_to_rule(row)

    def get_live_anchor(self) -> LiveStateAnchor:
        """Return the current rule-change epoch and the weights in force when it began."""
        with self._lock:
            cur = self._conn.cursor()
            epoch = self._get_meta(cur, _META_EPOCH) or 1
            base = self._get_meta(cur, _META_BASE_WEIGHTS) or {}
            return LiveStateAnchor(epoch=int(epoch), base_weights=base)

    def get_live_weights(self) -> dict[str, Any]:
        with self._lock:
            return self._get_meta(self._conn.cursor(), _META_LIVE_WEIGHTS) or {}

    def get_live_watermark(self) -> float:
        with self._lock:
            value = self._get_meta(self._conn.cursor(), _META_WATERMARK)
            return float(value) if value is not None else 0.0

    def publish_rule_version(
        self, expected_version: int, label: str, max_utilization_ratio: float, max_eccentricity_ratio: float,
        weight_fit: float, weight_load_balance: float, weight_moment_margin: float, weight_eccentricity_penalty: float,
    ) -> RiggingRuleRecord:
        """Atomically publish a new active rule version and open a fresh live epoch."""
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
            rule = self._row_to_rule(cur.execute("SELECT * FROM rigging_rules WHERE version = ?", (next_version,)).fetchone())
            self._open_epoch(cur, _rule_weights(rule))
            self._append_audit(cur, "publish_rule", next_version, "", {"previous_version": current_ver, "label": label}, now)
            return rule

    def _open_epoch(self, cur: sqlite3.Cursor, base_weights: dict[str, Any]) -> int:
        epoch = int(self._get_meta(cur, _META_EPOCH) or 0) + 1
        self._set_meta(cur, _META_EPOCH, epoch)
        self._set_meta(cur, _META_BASE_WEIGHTS, base_weights)
        self._set_meta(cur, _META_LIVE_WEIGHTS, base_weights)
        return epoch

    # ---------------------------------------------------------------- commits

    def record_batch_commit(
        self, batch_key: str, rule_version: int, watermark_ts: float, active_count: int, quarantined_count: int,
        state_digest: str, step: int, weights: dict[str, float], summary: dict[str, Any],
        entries: Sequence[dict[str, Any]] = (), applied_step: bool = True, request_digest: str = "",
    ) -> tuple[BatchCommitRecord, RankCheckpoint]:
        """Persist batch commit and checkpoint idempotently inside BEGIN IMMEDIATE.

        Replays and retransmissions of a retracted batch return the stored receipt without
        mutating WAL weights or live epoch state, so recommendations stay byte-stable.
        """
        now = time.time()
        entries_list = [dict(e) for e in entries]
        with self._immediate_tx() as cur:
            active = cur.execute("SELECT version FROM rigging_rules WHERE is_active = 1 LIMIT 1").fetchone()
            found = int(active["version"]) if active else -1
            if found != rule_version:
                raise OptimisticLockError(f"Commit version {rule_version} does not match active version {found}")
            existing = cur.execute("SELECT * FROM hoist_commits WHERE batch_key = ?", (batch_key,)).fetchone()
            if existing is not None:
                if bool(existing["tombstone"]):
                    # A retraction tombstone pre-dates this arrival: accept the data only as an
                    # audited no-op so the retracted batch can never re-enter the live board.
                    cur.execute("UPDATE hoist_commits SET resolved = 1 WHERE batch_key = ?", (batch_key,))
                    self._append_audit(
                        cur, "batch_after_tombstone", rule_version, batch_key,
                        {"incoming_digest": state_digest, "kept_status": "retracted"}, now,
                    )
                    ckpt_row = cur.execute(
                        "SELECT * FROM rank_checkpoints WHERE batch_key = ? ORDER BY checkpoint_id DESC LIMIT 1",
                        (batch_key,),
                    ).fetchone()
                    return self._row_to_commit(
                        cur.execute("SELECT * FROM hoist_commits WHERE batch_key = ?", (batch_key,)).fetchone()
                    ), (self._row_to_checkpoint(ckpt_row) if ckpt_row is not None else None)
                if bool(existing["fully_retracted"]):
                    self._append_audit(
                        cur, "batch_retransmit_after_retract", rule_version, batch_key,
                        {"incoming_digest": state_digest, "stored_digest": str(existing["state_digest"])}, now,
                    )
                    ckpt_row = cur.execute(
                        "SELECT * FROM rank_checkpoints WHERE batch_key = ? ORDER BY checkpoint_id DESC LIMIT 1", (batch_key,)
                    ).fetchone()
                    return self._row_to_commit(existing), self._row_to_checkpoint(ckpt_row)
                if str(existing["state_digest"]) != state_digest:
                    raise IdempotencyConflictError(f"Batch key '{batch_key}' already committed with different digest")
                if request_digest and str(existing["request_digest"]) and str(existing["request_digest"]) != request_digest:
                    raise IdempotencyConflictError(f"Batch key '{batch_key}' already committed with different payload")
                ckpt_row = cur.execute(
                    "SELECT * FROM rank_checkpoints WHERE batch_key = ? ORDER BY checkpoint_id DESC LIMIT 1", (batch_key,)
                ).fetchone()
                receipt = replace(self._row_to_commit(existing), idempotent_replay=True)
                return receipt, self._row_to_checkpoint(ckpt_row)

            epoch = int(self._get_meta(cur, _META_EPOCH) or 1)
            seq = self._next_seq(cur)
            cur.execute(
                "INSERT INTO hoist_commits (batch_key, rule_version, watermark_ts, active_count, quarantined_count, "
                "state_digest, status, created_ts, commit_seq, epoch, applied_step, fully_retracted, tombstone, "
                "resolved, entries_json, retracted_ids_json, request_digest) "
                "VALUES (?, ?, ?, ?, ?, ?, 'committed', ?, ?, ?, ?, 0, 0, 0, ?, '[]', ?)",
                (batch_key, rule_version, watermark_ts, active_count, quarantined_count, state_digest, now,
                 seq, epoch, 1 if applied_step else 0, json.dumps(entries_list, sort_keys=True), request_digest),
            )
            cur.execute(
                "INSERT INTO rank_checkpoints (rule_version, batch_key, step, weights_json, summary_json, digest, "
                "is_valid, created_ts, epoch) VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)",
                (rule_version, batch_key, step, json.dumps(weights, sort_keys=True),
                 json.dumps(summary, sort_keys=True), state_digest, now, epoch),
            )
            ckpt_id = int(cur.lastrowid)
            self._set_meta(cur, _META_LIVE_WEIGHTS, dict(weights))
            self._set_meta(cur, _META_WATERMARK, max(float(self._get_meta(cur, _META_WATERMARK) or 0.0), watermark_ts))
            self._append_audit(
                cur, "batch_commit", rule_version, batch_key,
                {"active_count": active_count, "quarantined_count": quarantined_count,
                 "digest": state_digest, "epoch": epoch, "applied_step": applied_step}, now,
            )
            ckpt_row = cur.execute("SELECT * FROM rank_checkpoints WHERE checkpoint_id = ?", (ckpt_id,)).fetchone()
            receipt = BatchCommitRecord(
                batch_key=batch_key, rule_version=rule_version, watermark_ts=watermark_ts,
                active_count=active_count, quarantined_count=quarantined_count, state_digest=state_digest,
                status="committed", idempotent_replay=False, created_ts=now, epoch=epoch,
                applied_step=applied_step, fully_retracted=False, request_digest=request_digest,
                entries=tuple(entries_list), retracted_ids=(),
            )
            return receipt, self._row_to_checkpoint(ckpt_row)

    def get_batch_commit(self, batch_key: str) -> BatchCommitRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM hoist_commits WHERE batch_key = ?", (batch_key,)).fetchone()
            return self._row_to_commit(row) if row is not None else None

    def list_commits_for_epoch(self, epoch: int) -> list[BatchCommitRecord]:
        """Durably ordered live-epoch commits (including fully retracted ones)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM hoist_commits WHERE epoch = ? AND tombstone = 0 ORDER BY commit_seq ASC",
                (epoch,),
            ).fetchall()
            return [self._row_to_commit(r) for r in rows]

    def count_pending_tombstones(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM hoist_commits WHERE tombstone = 1 AND resolved = 0"
            ).fetchone()
            return int(row["cnt"])

    def resolve_tombstone(self, batch_key: str, arrived_digest: str = "") -> bool:
        """Mark a pre-arrival recall as reconciled once the recalled batch has surfaced."""
        now = time.time()
        with self._immediate_tx() as cur:
            row = cur.execute(
                "SELECT * FROM hoist_commits WHERE batch_key = ? AND tombstone = 1 AND resolved = 0",
                (batch_key,),
            ).fetchone()
            if row is None:
                return False
            cur.execute("UPDATE hoist_commits SET resolved = 1 WHERE batch_key = ?", (batch_key,))
            self._append_audit(
                cur, "batch_after_tombstone", int(row["rule_version"]), batch_key,
                {"incoming_digest": arrived_digest, "kept_status": "retracted"}, now,
            )
            return True

    # ------------------------------------------------------------- retraction

    def retract_batch(
        self,
        batch_key: str,
        reason: str,
        candidate_ids: Sequence[str] | None = None,
    ) -> BatchCommitRecord:
        """Retract a whole batch (or named candidates) and durably record the tombstone.

        Unknown batch keys create a tombstone so a fault batch that has not arrived yet is
        rejected on arrival instead of silently entering the recommendation board.
        """
        now = time.time()
        requested = None if candidate_ids is None else tuple(dict.fromkeys(str(c) for c in candidate_ids))
        with self._immediate_tx() as cur:
            row = cur.execute("SELECT * FROM hoist_commits WHERE batch_key = ?", (batch_key,)).fetchone()
            if row is None:
                active = cur.execute("SELECT version FROM rigging_rules WHERE is_active = 1 LIMIT 1").fetchone()
                rule_version = int(active["version"]) if active else 0
                epoch = int(self._get_meta(cur, _META_EPOCH) or 1)
                cur.execute(
                    "INSERT INTO hoist_commits (batch_key, rule_version, watermark_ts, active_count, "
                    "quarantined_count, state_digest, status, created_ts, commit_seq, epoch, applied_step, "
                    "fully_retracted, tombstone, resolved, entries_json, retracted_ids_json) "
                    "VALUES (?, ?, 0.0, 0, 0, '', 'retracted', ?, ?, ?, 0, 1, 1, 0, '[]', '[]')",
                    (batch_key, rule_version, now, self._next_seq(cur), epoch),
                )
                self._append_audit(cur, "batch_retract_tombstone", rule_version, batch_key, {"reason": reason}, now)
                return self._row_to_commit(
                    cur.execute("SELECT * FROM hoist_commits WHERE batch_key = ?", (batch_key,)).fetchone()
                )

            entries = json.loads(row["entries_json"])
            entry_ids = {str(e["candidate_id"]) for e in entries}
            prior = {str(cid) for cid in json.loads(row["retracted_ids_json"])}
            if requested is None:
                merged = entry_ids | prior
            else:
                merged = prior | set(requested)
            fully = entry_ids.issubset(merged) if entry_ids else True
            cur.execute(
                "UPDATE hoist_commits SET status = 'retracted', fully_retracted = ?, retracted_ids_json = ? "
                "WHERE batch_key = ?",
                (1 if fully else 0, json.dumps(sorted(merged)), batch_key),
            )
            cur.execute("UPDATE rank_checkpoints SET is_valid = 0 WHERE batch_key = ?", (batch_key,))
            self._append_audit(
                cur, "batch_retract", int(row["rule_version"]), batch_key,
                {"reason": reason, "requested": sorted(requested) if requested is not None else "whole_batch",
                 "fully_retracted": fully, "retracted_ids": sorted(merged)},
                now,
            )
            return self._row_to_commit(
                cur.execute("SELECT * FROM hoist_commits WHERE batch_key = ?", (batch_key,)).fetchone()
            )

    # ---------------------------------------------------------------- rollback

    def rollback_to_version(self, target_version: int, expected_version: int) -> RollbackResult:
        """Roll back active rule to target_version, invalidate checkpoints, and open a new epoch."""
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
            target_row = cur.execute("SELECT * FROM rigging_rules WHERE version = ?", (target_version,)).fetchone()
            target_rule = self._row_to_rule(target_row)
            if restored_row is not None:
                weights = json.loads(restored_row["weights_json"])
                weights = dict(weights)
                weights["rule_version"] = target_version
                restored_checkpoint = self._row_to_checkpoint(restored_row)
            else:
                weights = _rule_weights(target_rule)
                restored_checkpoint = None
            self._open_epoch(cur, weights)
            self._append_audit(
                cur, "rollback_rule", target_version, "",
                {"previous_version": current_ver, "invalidated_checkpoints": invalidated_count}, now,
            )
            return RollbackResult(
                previous_version=current_ver, active_rule=target_rule,
                invalidated_checkpoints=invalidated_count,
                restored_checkpoint=restored_checkpoint,
                restored_weights=weights,
            )

    # ------------------------------------------------------- publication audit

    def record_publication(
        self,
        rule_version: int,
        decision: str,
        reason: str,
        digest: str,
        candidate_count: int,
        metrics: dict[str, Any] | None = None,
    ) -> RankPublication:
        """Persist the evidence behind a publish/defer board decision."""
        now = time.time()
        metrics = dict(metrics or {})
        with self._immediate_tx() as cur:
            cur.execute(
                "INSERT INTO rank_publications (rule_version, decision, reason, digest, candidate_count, "
                "metrics_json, created_ts) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (rule_version, decision, reason, digest, candidate_count, json.dumps(metrics, sort_keys=True), now),
            )
            pub_id = int(cur.lastrowid)
            self._append_audit(
                cur, "board_publish" if decision == "publish" else "board_defer",
                rule_version, "", {"reason": reason, "digest": digest, "metrics": metrics}, now,
            )
            return RankPublication(
                publication_id=pub_id, rule_version=rule_version, decision=decision, reason=reason,
                digest=digest, candidate_count=candidate_count, metrics=metrics, created_ts=now,
            )

    def list_publications(self, limit: int = 50) -> list[RankPublication]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM rank_publications ORDER BY publication_id DESC LIMIT ?", (max(1, limit),)
            ).fetchall()
            return [
                RankPublication(
                    publication_id=int(r["publication_id"]), rule_version=int(r["rule_version"]),
                    decision=str(r["decision"]), reason=str(r["reason"]), digest=str(r["digest"]),
                    candidate_count=int(r["candidate_count"]), metrics=json.loads(r["metrics_json"]),
                    created_ts=float(r["created_ts"]),
                )
                for r in rows
            ]

    def get_latest_publication(self) -> RankPublication | None:
        pubs = self.list_publications(limit=1)
        return pubs[0] if pubs else None

    # ----------------------------------------------------------- checkpoints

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

    def get_checkpoint_for_batch(self, batch_key: str) -> RankCheckpoint | None:
        """Latest checkpoint for a specific batch key (valid or invalidated)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM rank_checkpoints WHERE batch_key = ? ORDER BY checkpoint_id DESC LIMIT 1",
                (batch_key,),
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
