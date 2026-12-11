"""End-to-end rigging alignment workflow propagating rule versions across all modules."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import threading
import time
from typing import Any, Sequence

from truss_rig_align.hoist_grid_intake.facade import HoistGridIntakeService
from truss_rig_align.hoist_grid_intake.schemas import HoistCandidate, IntakePolicy
from truss_rig_align.overload_rank_gate.facade import OverloadRankGateService
from truss_rig_align.overload_rank_gate.schemas import OverloadGateConfig
from truss_rig_align.rig_load_scaler.facade import RigLoadScalerService
from truss_rig_align.rig_load_scaler.schemas import RigScalingConfig
from truss_rig_align.rigging_ver_wal.facade import RiggingVersionWalStore
from truss_rig_align.rigging_ver_wal.schemas import (
    BatchCommitRecord,
    IdempotencyConflictError,
    OptimisticLockError,
    RiggingRuleRecord,
)
from truss_rig_align.span_rank_reducer.facade import SpanRankReducerService
from truss_rig_align.span_rank_reducer.schemas import (
    FixedPointEntry,
    RankFeatureConfig,
    RankedCandidate,
    ShardRankAccumulator,
)
from truss_rig_align.truss_parity_probe.facade import TrussParityProbeService
from truss_rig_align.truss_score_accum.facade import TrussScoreAccumulatorService
from truss_rig_align.truss_score_accum.schemas import ScoreOptimConfig, WeightVector


@dataclass(frozen=True)
class BoardPublishPolicy:
    """Response/memory budget governing when the recommendation board may be published.

    Publishing is a side effect the loading crew consumes, so it is only performed when
    the batch finished inside the latency budget, the live accumulator stays inside its
    memory budget, and no fault-batch retraction is still awaiting reconciliation.
    """

    latency_budget_ms: float = 250.0
    max_batch_candidates: int = 5_000
    max_live_candidates: int = 50_000
    allow_publish_with_pending_retractions: bool = False


@dataclass
class _LiveSnapshot:
    """In-memory live state captured before a mutation that a WAL conflict may abort."""

    entries: dict[str, FixedPointEntry]
    total_score_fp: int
    total_z_load_fp: int
    total_z_moment_fp: int
    record_count: int
    span_score_fp: dict[str, int]
    span_counts: dict[str, int]
    retracted_ids: set[str]
    weights: WeightVector
    grad_fit_fp: int
    grad_load_fp: int
    grad_moment_fp: int
    grad_ecc_fp: int
    grad_sample_count: int
    last_watermark_ts: float = 0.0


def _content_digest(candidates: Sequence[HoistCandidate], watermark_ts: float) -> str:
    """Order-independent content digest: the same batch retransmitted is recognized as a replay."""
    hasher = hashlib.sha256()
    hasher.update(f"wm={float(watermark_ts)!r};n={len(candidates)}".encode("utf-8"))
    rows = sorted(
        json.dumps(c.to_dict(), sort_keys=True, separators=(",", ":"))
        for c in candidates
    )
    for row in rows:
        hasher.update(b"|")
        hasher.update(row.encode("utf-8"))
    return hasher.hexdigest()


def _rank_public_row(cand: RankedCandidate) -> dict[str, Any]:
    """Serialize a ranked hoist candidate for the live recommendation board."""
    return {
        "rank": cand.rank,
        "candidate_id": cand.candidate_id,
        "span_id": cand.span_id,
        "hoist_point_id": cand.hoist_point_id,
        "aligned_score": cand.aligned_score,
        "fixed_point_score": cand.fixed_point_score,
        "utilization_ratio": cand.utilization_ratio,
        "eccentricity_ratio": cand.eccentricity_ratio,
        "rule_version": cand.rule_version,
    }


def _publication_payload(publication: Any, batch_key: str) -> dict[str, Any]:
    """Flatten a persisted publication record into the API response shape."""
    return {
        "publication_id": publication.publication_id,
        "batch_key": batch_key,
        "decision": publication.decision,
        "reason": publication.reason,
        "digest": publication.digest,
        "candidate_count": publication.candidate_count,
        "metrics": publication.metrics,
    }


class RiggingAlignmentWorkflow:
    """Coordinates intake, scaling, fixed-point ranking, gradient steps, gating, and WAL state."""

    def __init__(
        self,
        db_path: str = ":memory:",
        publish_policy: BoardPublishPolicy | None = None,
    ) -> None:
        self._policy = publish_policy or BoardPublishPolicy()
        self._mutex = threading.RLock()
        self._wal = RiggingVersionWalStore(db_path=db_path)
        active_rule = self._wal.get_active_rule()

        self._intake = HoistGridIntakeService()
        self._scaler = RigLoadScalerService(RigScalingConfig(rule_version=active_rule.version))
        self._reducer = SpanRankReducerService(self._rule_to_rank_config(active_rule))
        self._gate = OverloadRankGateService(self._rule_to_gate_config(active_rule))
        self._accum = TrussScoreAccumulatorService(
            initial_weights=self._rule_to_weights(active_rule, step=0),
            config=ScoreOptimConfig(rule_version=active_rule.version),
        )
        self._live_acc: ShardRankAccumulator = self._reducer.new_accumulator()
        self._last_watermark_ts: float = 0.0
        self._restore_live_state_from_wal()

    def close(self) -> None:
        """Close the WAL connection cleanly."""
        self._wal.close()

    @staticmethod
    def _rule_to_rank_config(rule: RiggingRuleRecord) -> RankFeatureConfig:
        return RankFeatureConfig(
            rule_version=rule.version,
            weight_fit=rule.weight_fit,
            weight_load_balance=rule.weight_load_balance,
            weight_moment_margin=rule.weight_moment_margin,
            weight_eccentricity_penalty=rule.weight_eccentricity_penalty,
        )

    @staticmethod
    def _rule_to_gate_config(rule: RiggingRuleRecord) -> OverloadGateConfig:
        return OverloadGateConfig(
            rule_version=rule.version,
            max_utilization_ratio=rule.max_utilization_ratio,
            max_eccentricity_ratio=rule.max_eccentricity_ratio,
        )

    @staticmethod
    def _rule_to_weights(rule: RiggingRuleRecord, step: int = 0) -> WeightVector:
        return WeightVector(
            weight_fit=rule.weight_fit,
            weight_load_balance=rule.weight_load_balance,
            weight_moment_margin=rule.weight_moment_margin,
            weight_eccentricity_penalty=rule.weight_eccentricity_penalty,
            step=step,
            rule_version=rule.version,
        )

    def _propagate_rule(
        self,
        rule: RiggingRuleRecord,
        restored_weights: WeightVector | None = None,
        reset_live: bool = True,
    ) -> int:
        """Propagate active WAL rule version across all 4 stateful downstream modules."""
        self._scaler.sync_config(RigScalingConfig(rule_version=rule.version))
        self._reducer.sync_config(self._rule_to_rank_config(rule))
        self._gate.sync_config(self._rule_to_gate_config(rule))
        weights = restored_weights or self._rule_to_weights(rule, step=0)
        discarded = self._accum.sync_rule_version(
            new_rule_version=rule.version,
            restored_weights=weights,
        )
        if reset_live:
            self._live_acc = self._reducer.new_accumulator()
        return discarded

    def _snapshot_live(self) -> _LiveSnapshot:
        acc = self._live_acc
        buf = self._accum.buffer
        return _LiveSnapshot(
            entries=dict(acc.entries),
            total_score_fp=acc.total_score_fp,
            total_z_load_fp=acc.total_z_load_fp,
            total_z_moment_fp=acc.total_z_moment_fp,
            record_count=acc.record_count,
            span_score_fp=dict(acc.span_score_fp),
            span_counts=dict(acc.span_counts),
            retracted_ids=set(acc.retracted_ids),
            weights=self._accum.weights,
            grad_fit_fp=buf.g_fit_fp,
            grad_load_fp=buf.g_load_fp,
            grad_moment_fp=buf.g_moment_fp,
            grad_ecc_fp=buf.g_ecc_fp,
            grad_sample_count=buf.sample_count,
            last_watermark_ts=self._last_watermark_ts,
        )

    def _restore_snapshot(self, snap: _LiveSnapshot) -> None:
        acc = self._live_acc
        acc.entries = dict(snap.entries)
        acc.total_score_fp = snap.total_score_fp
        acc.total_z_load_fp = snap.total_z_load_fp
        acc.total_z_moment_fp = snap.total_z_moment_fp
        acc.record_count = snap.record_count
        acc.span_score_fp = dict(snap.span_score_fp)
        acc.span_counts = dict(snap.span_counts)
        acc.retracted_ids = set(snap.retracted_ids)
        self._accum.restore_snapshot(
            weights=snap.weights,
            g_fit_fp=snap.grad_fit_fp,
            g_load_fp=snap.grad_load_fp,
            g_moment_fp=snap.grad_moment_fp,
            g_ecc_fp=snap.grad_ecc_fp,
            sample_count=snap.grad_sample_count,
        )
        self._last_watermark_ts = snap.last_watermark_ts

    def _restore_live_state_from_wal(self) -> None:
        """Rebuild the live ranking board from durable commits of the current epoch.

        The board is reconstructed from exact fixed-point payloads and retraction
        tombstones, so a restart yields the same recommendation and reconciliation
        totals as the pre-restart retracted state.
        """
        anchor = self._wal.get_live_anchor()
        stored = self._wal.get_live_weights()
        if stored:
            active = self._wal.get_active_rule()
            self._accum.restore_snapshot(
                weights=WeightVector(
                    weight_fit=float(stored["weight_fit"]),
                    weight_load_balance=float(stored["weight_load_balance"]),
                    weight_moment_margin=float(stored["weight_moment_margin"]),
                    weight_eccentricity_penalty=float(stored["weight_eccentricity_penalty"]),
                    step=int(stored.get("step", 0)),
                    rule_version=active.version,
                ),
                g_fit_fp=0,
                g_load_fp=0,
                g_moment_fp=0,
                g_ecc_fp=0,
                sample_count=0,
            )
        self._live_acc = self._reducer.new_accumulator()
        for commit in self._wal.list_commits_for_epoch(anchor.epoch):
            if commit.rule_version != self._reducer.config.rule_version:
                continue
            retracted = set(commit.retracted_ids)
            entries = [
                FixedPointEntry.from_dict(payload)
                for payload in commit.entries
                if str(payload["candidate_id"]) not in retracted
            ]
            if entries:
                self._reducer.add_entries(self._live_acc, entries)
        self._last_watermark_ts = self._wal.get_live_watermark()

    def _live_board_payload(self) -> dict[str, Any]:
        summary = self._reducer.finalize_ranking(self._live_acc)
        gate = self._gate.evaluate_candidates(summary.ranked_candidates, span_stats=None)
        return {
            "digest": summary.digest,
            "candidate_count": summary.candidate_count,
            "sum_aligned_score": summary.sum_aligned_score,
            "mean_aligned_score": summary.mean_aligned_score,
            "top_candidate_ids": [c.candidate_id for c in summary.ranked_candidates[:10]],
            "ranked_candidates": [_rank_public_row(c) for c in summary.ranked_candidates],
            "gate": {
                "approved_count": gate.approved_count,
                "quarantined_count": gate.quarantined_count,
                "weight_sum": gate.weight_sum,
                "selection_weights": {c.candidate_id: c.selection_weight for c in gate.approved},
            },
        }

    def submit_batch(
        self,
        batch_key: str,
        candidates: Sequence[HoistCandidate],
        watermark_ts: float,
        expected_version: int | None = None,
        apply_weight_step: bool = True,
    ) -> dict[str, Any]:
        """Execute full batch-numeric alignment pipeline and commit idempotently to WAL.

        The in-memory live board and optimizer weights only advance when the WAL transaction
        commits. Retransmissions of an already-committed batch (or any conflict rejection)
        leave recommendations and weights exactly as they were. Concurrent submissions are
        serialized so two retransmissions of one batch cannot both mutate the live board.
        """
        with self._mutex:
            return self._submit_batch_locked(
                batch_key, candidates, watermark_ts, expected_version, apply_weight_step
            )

    def _submit_batch_locked(
        self,
        batch_key: str,
        candidates: Sequence[HoistCandidate],
        watermark_ts: float,
        expected_version: int | None,
        apply_weight_step: bool,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        active_rule = self._wal.get_active_rule()
        if expected_version is not None and active_rule.version != expected_version:
            raise OptimisticLockError(
                f"Expected rule version {expected_version}, active version is {active_rule.version}"
            )
        if self._scaler.rule_version != active_rule.version:
            self._propagate_rule(active_rule)

        # Pre-flight: resolve an existing commit before doing any numeric work so that replays,
        # conflicting retransmissions, and post-retraction resends never mutate live state.
        # A retransmission is only a replay when its pure content digest matches; retracted
        # batches are never re-derived, so they stay out of the board even if re-sent.
        existing = self._wal.get_batch_commit(batch_key)
        if existing is not None:
            incoming_digest = _content_digest(candidates, watermark_ts)
            if existing.status != "retracted" and existing.request_digest != incoming_digest:
                raise IdempotencyConflictError(
                    f"Batch key '{batch_key}' already committed with different digest"
                )
            return self._replay_existing_batch(existing, active_rule, started, incoming_digest)

        policy = IntakePolicy(watermark_ts=watermark_ts)
        intake_res = self._intake.ingest_batch(candidates, policy)
        scaled = self._scaler.scale_records(intake_res.active_records)

        batch_acc = self._reducer.new_accumulator()
        self._reducer.add_candidates(batch_acc, scaled.candidates)
        summary = self._reducer.finalize_ranking(batch_acc)

        gate_report = self._gate.evaluate_candidates(
            summary.ranked_candidates,
            span_stats=scaled.span_stats,
        )

        snapshot = self._snapshot_live()
        self._reducer.add_entries(self._live_acc, batch_acc.entries.values())
        self._accum.accumulate_candidates(summary.ranked_candidates)
        step_receipt = self._accum.apply_accumulated_step() if apply_weight_step else None
        weights_dict = self._accum.weights.to_dict()

        try:
            commit_rec, checkpoint = self._wal.record_batch_commit(
                batch_key=batch_key,
                rule_version=active_rule.version,
                watermark_ts=watermark_ts,
                active_count=intake_res.active_count,
                quarantined_count=gate_report.quarantined_count,
                state_digest=summary.digest,
                step=self._accum.weights.step,
                weights=weights_dict,
                summary=summary.to_dict(),
                entries=[e.to_dict() for e in batch_acc.entries.values()],
                applied_step=apply_weight_step,
                request_digest=_content_digest(candidates, watermark_ts),
            )
        except Exception:
            self._restore_snapshot(snapshot)
            raise

        if commit_rec.idempotent_replay:
            # Another process committed this batch between our pre-flight check and the WAL
            # transaction. Roll back our speculative in-memory step and adopt durable state
            # so the recommendation board and weights stay authoritative exactly once.
            self._restore_snapshot(snapshot)
            self._restore_live_state_from_wal()
            live_summary = self._reducer.finalize_ranking(self._live_acc)
            return {
                "batch_key": commit_rec.batch_key,
                "rule_version": active_rule.version,
                "idempotent_replay": True,
                "checkpoint_id": checkpoint.checkpoint_id if checkpoint is not None else None,
                "checkpoint_digest": commit_rec.state_digest,
                "intake": intake_res.to_summary(),
                "ranking": summary.to_dict(),
                "gate": gate_report.to_dict(),
                "optimizer_step": None,
                "board": self._decide_board_publication(
                    batch_key=batch_key,
                    rule_version=active_rule.version,
                    live_digest=live_summary.digest,
                    batch_candidate_count=summary.candidate_count,
                    elapsed_ms=(time.perf_counter() - started) * 1000.0,
                    replay=True,
                ),
            }

        live_digest = self._reducer.finalize_ranking(self._live_acc).digest
        self._last_watermark_ts = max(self._last_watermark_ts, watermark_ts)
        board = self._decide_board_publication(
            batch_key=batch_key,
            rule_version=active_rule.version,
            live_digest=live_digest,
            batch_candidate_count=summary.candidate_count,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )
        return {
            "batch_key": commit_rec.batch_key,
            "rule_version": active_rule.version,
            "idempotent_replay": commit_rec.idempotent_replay,
            "checkpoint_id": checkpoint.checkpoint_id,
            "checkpoint_digest": checkpoint.digest,
            "intake": intake_res.to_summary(),
            "ranking": summary.to_dict(),
            "gate": gate_report.to_dict(),
            "optimizer_step": step_receipt.to_dict() if step_receipt else None,
            "board": board,
        }

    def _replay_existing_batch(
        self,
        existing: BatchCommitRecord,
        active_rule: RiggingRuleRecord,
        started: float,
        incoming_digest: str,
    ) -> dict[str, Any]:
        """Return the durable receipt for a known batch key without touching live state."""
        if existing.rule_version != active_rule.version:
            raise OptimisticLockError(
                f"Batch '{existing.batch_key}' was committed under rule version "
                f"{existing.rule_version}; active version is {active_rule.version}"
            )
        if existing.tombstone:
            self._wal.resolve_tombstone(existing.batch_key, arrived_digest=incoming_digest)
            existing = self._wal.get_batch_commit(existing.batch_key) or existing
        if existing.status == "retracted":
            self._wal.retract_batch(existing.batch_key, reason="retransmit_after_retract")
        checkpoint = None if existing.tombstone else self._wal.get_checkpoint_for_batch(existing.batch_key)
        summary = checkpoint.summary if checkpoint is not None else {}
        live_summary = self._reducer.finalize_ranking(self._live_acc)
        return {
            "batch_key": existing.batch_key,
            "rule_version": existing.rule_version,
            "idempotent_replay": True,
            "replayed_after_retraction": existing.status == "retracted",
            "incoming_digest_matches": (existing.state_digest == incoming_digest),
            "checkpoint_id": checkpoint.checkpoint_id if checkpoint is not None else None,
            "checkpoint_digest": existing.state_digest,
            "intake": {
                "active_count": existing.active_count,
                "quarantined_count": existing.quarantined_count,
                "watermark_ts": existing.watermark_ts,
            },
            "ranking": summary,
            "gate": {"quarantined_count": existing.quarantined_count},
            "optimizer_step": None,
            "board": self._decide_board_publication(
                batch_key=existing.batch_key,
                rule_version=active_rule.version,
                live_digest=live_summary.digest,
                batch_candidate_count=existing.active_count,
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
                replay=True,
            ),
        }

    def _decide_board_publication(
        self,
        batch_key: str,
        rule_version: int,
        live_digest: str,
        batch_candidate_count: int,
        elapsed_ms: float,
        replay: bool = False,
    ) -> dict[str, Any]:
        """Apply the response/memory budget and durably record the publish-or-defer evidence."""
        pending = self._wal.count_pending_tombstones()
        live_count = self._live_acc.record_count
        reasons: list[str] = []
        if elapsed_ms > self._policy.latency_budget_ms:
            reasons.append("latency_budget_exceeded")
        if batch_candidate_count > self._policy.max_batch_candidates:
            reasons.append("batch_candidate_budget_exceeded")
        if live_count > self._policy.max_live_candidates:
            reasons.append("live_candidate_budget_exceeded")
        if pending > 0 and not self._policy.allow_publish_with_pending_retractions:
            reasons.append("pending_fault_retractions")
        decision = "defer" if reasons else "publish"
        metrics = {
            "elapsed_ms": round(elapsed_ms, 4),
            "latency_budget_ms": self._policy.latency_budget_ms,
            "batch_candidate_count": batch_candidate_count,
            "max_batch_candidates": self._policy.max_batch_candidates,
            "live_candidate_count": live_count,
            "max_live_candidates": self._policy.max_live_candidates,
            "pending_fault_retractions": pending,
            "replay": replay,
        }
        publication = self._wal.record_publication(
            rule_version=rule_version,
            decision=decision,
            reason=",".join(reasons) if reasons else "within_budget_and_reconciled",
            digest=live_digest,
            candidate_count=live_count,
            metrics=metrics,
        )
        return _publication_payload(publication, batch_key)

    def publish_new_rule(
        self,
        expected_version: int,
        label: str,
        max_utilization_ratio: float,
        max_eccentricity_ratio: float,
        weight_fit: float,
        weight_load_balance: float,
        weight_moment_margin: float,
        weight_eccentricity_penalty: float,
    ) -> dict[str, Any]:
        """Publish a new rule version and isolate/reset downstream accumulators."""
        with self._mutex:
            return self._publish_rule_locked(
                expected_version, label, max_utilization_ratio, max_eccentricity_ratio,
                weight_fit, weight_load_balance, weight_moment_margin, weight_eccentricity_penalty,
            )

    def _publish_rule_locked(
        self,
        expected_version: int,
        label: str,
        max_utilization_ratio: float,
        max_eccentricity_ratio: float,
        weight_fit: float,
        weight_load_balance: float,
        weight_moment_margin: float,
        weight_eccentricity_penalty: float,
    ) -> dict[str, Any]:
        new_rule = self._wal.publish_rule_version(
            expected_version=expected_version,
            label=label,
            max_utilization_ratio=max_utilization_ratio,
            max_eccentricity_ratio=max_eccentricity_ratio,
            weight_fit=weight_fit,
            weight_load_balance=weight_load_balance,
            weight_moment_margin=weight_moment_margin,
            weight_eccentricity_penalty=weight_eccentricity_penalty,
        )
        discarded = self._propagate_rule(new_rule)
        return {
            "active_rule": new_rule.to_dict(),
            "discarded_stale_grad_samples": discarded,
        }

    def rollback_rule_version(
        self,
        target_version: int,
        expected_version: int,
    ) -> dict[str, Any]:
        """Roll back WAL rule version and resync all downstream modules cleanly."""
        with self._mutex:
            return self._rollback_locked(target_version, expected_version)

    def _rollback_locked(self, target_version: int, expected_version: int) -> dict[str, Any]:
        res = self._wal.rollback_to_version(
            target_version=target_version,
            expected_version=expected_version,
        )
        restored_weights = None
        if res.restored_weights:
            w = res.restored_weights
            restored_weights = WeightVector(
                weight_fit=float(w["weight_fit"]),
                weight_load_balance=float(w["weight_load_balance"]),
                weight_moment_margin=float(w["weight_moment_margin"]),
                weight_eccentricity_penalty=float(w["weight_eccentricity_penalty"]),
                step=int(w.get("step", 0)),
                rule_version=res.active_rule.version,
            )
        discarded = self._propagate_rule(res.active_rule, restored_weights=restored_weights)
        # A rollback opens a new live epoch; rebuild the board from that epoch's (empty) commits.
        self._restore_live_state_from_wal()
        payload = res.to_dict()
        payload["discarded_stale_grad_samples"] = discarded
        return payload

    def retract_candidates(
        self,
        batch_key: str,
        candidate_ids: Sequence[str] | None = None,
        reason: str = "late_shard_correction",
    ) -> dict[str, Any]:
        """Retract a fault batch (or named candidates) and reconcile the live board.

        With ``candidate_ids`` omitted the whole batch is withdrawn; the live accumulator is
        then rebuilt deterministically from WAL so the ranking and totals match a run that
        never accepted the batch. With explicit ids those candidates are removed exactly and
        the partial retraction is persisted. A batch key not yet seen becomes a tombstone so
        its later arrival cannot enter the board. Named candidates never create a tombstone.
        """
        with self._mutex:
            return self._retract_locked(batch_key, candidate_ids, reason)

    def _retract_locked(
        self,
        batch_key: str,
        candidate_ids: Sequence[str] | None,
        reason: str,
    ) -> dict[str, Any]:
        known = self._wal.get_batch_commit(batch_key)
        if candidate_ids is not None and known is None:
            raise KeyError(f"Unknown batch_key '{batch_key}' for partial retraction")
        commit = self._wal.retract_batch(
            batch_key=batch_key,
            reason=reason,
            candidate_ids=candidate_ids,
        )
        if candidate_ids is None:
            self._restore_live_state_from_wal()
            retracted_ids = sorted(commit.retracted_ids)
        else:
            retracted_ids = self._reducer.retract_many(self._live_acc, candidate_ids)
        live_summary = self._reducer.finalize_ranking(self._live_acc)
        board = self._decide_board_publication(
            batch_key=batch_key,
            rule_version=commit.rule_version,
            live_digest=live_summary.digest,
            batch_candidate_count=0,
            elapsed_ms=0.0,
        )
        return {
            "batch_key": commit.batch_key,
            "status": commit.status,
            "fully_retracted": commit.fully_retracted,
            "retracted_candidate_ids": retracted_ids,
            "live_digest": live_summary.digest,
            "live_candidate_count": live_summary.candidate_count,
            "live_sum_aligned_score": live_summary.sum_aligned_score,
            "board": board,
        }

    def get_state(self) -> dict[str, Any]:
        """Inspect current active rule version, weights, live digest, and latest checkpoint."""
        with self._mutex:
            active_rule = self._wal.get_active_rule()
            latest_ckpt = self._wal.get_latest_checkpoint(rule_version=active_rule.version)
            live_summary = self._reducer.finalize_ranking(self._live_acc)
            latest_publication = self._wal.get_latest_publication()
            return {
                "active_rule": active_rule.to_dict(),
                "watermark_ts": self._last_watermark_ts,
                "weights": self._accum.weights.to_dict(),
                "discarded_stale_grad_samples": self._accum.discarded_stale_samples,
                "live_accumulator": live_summary.to_dict(),
                "live_board": self._live_board_payload(),
                "latest_checkpoint": latest_ckpt.to_dict() if latest_ckpt else None,
                "latest_publication": latest_publication.to_dict() if latest_publication else None,
                "pending_fault_retractions": self._wal.count_pending_tombstones(),
                "publish_policy": {
                    "latency_budget_ms": self._policy.latency_budget_ms,
                    "max_batch_candidates": self._policy.max_batch_candidates,
                    "max_live_candidates": self._policy.max_live_candidates,
                    "allow_publish_with_pending_retractions": self._policy.allow_publish_with_pending_retractions,
                },
            }

    def get_audit_log(self, limit: int = 50) -> dict[str, Any]:
        """Return recent WAL audit entries."""
        events = self._wal.list_audit_events(limit=limit)
        return {
            "count": len(events),
            "events": [e.to_dict() for e in events],
        }

    def get_publications(self, limit: int = 50) -> dict[str, Any]:
        """Return durable board publish/defer evidence, newest first."""
        publications = self._wal.list_publications(limit=limit)
        return {
            "count": len(publications),
            "publications": [p.to_dict() for p in publications],
        }

    def run_demo(self) -> dict[str, Any]:
        """Execute a complete synthetic rigging alignment and five-mode parity demo."""
        watermark = 1730000000.0
        probe = TrussParityProbeService(rule_version=self._wal.get_active_rule().version)
        candidates = probe.build_synthetic_candidates(
            count=36,
            seed=9918,
            watermark_ts=watermark,
            baseline_offset_kn=1_000_000.0,
            include_anomalies=True,
        )
        batch_res = self.submit_batch(
            batch_key="demo-truss-batch-001",
            candidates=candidates,
            watermark_ts=watermark,
        )
        parity = probe.verify_five_mode_parity(candidates, watermark_ts=watermark)
        return {
            "active_rule_version": batch_res["rule_version"],
            "watermark_ts": watermark,
            "checkpoint_digest": batch_res["checkpoint_digest"],
            "intake": batch_res["intake"],
            "gate": {
                "approved_count": batch_res["gate"]["approved_count"],
                "quarantined_count": batch_res["gate"]["quarantined_count"],
                "weight_sum": batch_res["gate"]["weight_sum"],
                "quarantine_breakdown": batch_res["gate"]["quarantine_breakdown"],
            },
            "parity": {
                "passed": parity.passed,
                "max_score_delta": parity.max_score_delta,
                "max_weight_delta": parity.max_weight_delta,
                "rank_order_identical": parity.rank_order_identical,
                "digest_identical": parity.digest_identical,
                "padded_parity_passed": parity.padded_parity_passed,
                "retraction_parity_passed": parity.retraction_parity_passed,
            },
        }

    def run_fault_replay(self) -> dict[str, Any]:
        """Replay five-mode parity, optimistic-lock conflict, and rollback buffer isolation."""
        watermark = 1730000500.0
        probe = TrussParityProbeService(rule_version=1)
        candidates = probe.build_synthetic_candidates(
            count=28,
            seed=4242,
            watermark_ts=watermark,
            baseline_offset_kn=5_000_000.0,
            include_anomalies=True,
        )
        parity = probe.verify_five_mode_parity(candidates, watermark_ts=watermark)

        # Submit batch under v1, buffer uncommitted gradients, switch to v2, verify stale conflict & rollback.
        self.submit_batch("fault-b1", candidates[:16], watermark_ts=watermark, apply_weight_step=True)
        self.submit_batch("fault-b2", candidates[16:], watermark_ts=watermark, apply_weight_step=False)
        buffered_before_switch = self._accum.buffer.sample_count

        pub = self.publish_new_rule(
            expected_version=1,
            label="tight-safety-v2",
            max_utilization_ratio=0.78,
            max_eccentricity_ratio=0.20,
            weight_fit=0.50,
            weight_load_balance=0.25,
            weight_moment_margin=0.15,
            weight_eccentricity_penalty=0.10,
        )
        stale_lock_rejected = False
        try:
            self.publish_new_rule(
                expected_version=1,
                label="stale-writer-v2b",
                max_utilization_ratio=0.80,
                max_eccentricity_ratio=0.22,
                weight_fit=0.40,
                weight_load_balance=0.30,
                weight_moment_margin=0.20,
                weight_eccentricity_penalty=0.10,
            )
        except OptimisticLockError:
            stale_lock_rejected = True

        rollback = self.rollback_rule_version(target_version=1, expected_version=2)
        all_passed = (
            parity.passed
            and buffered_before_switch > 0
            and pub["discarded_stale_grad_samples"] == buffered_before_switch
            and stale_lock_rejected
            and rollback["active_rule"]["version"] == 1
        )
        return {
            "passed": all_passed,
            "parity": parity.to_dict(),
            "stale_grad_samples_purged": pub["discarded_stale_grad_samples"],
            "optimistic_lock_rejected_stale_writer": stale_lock_rejected,
            "rolled_back_to_version": rollback["active_rule"]["version"],
        }
