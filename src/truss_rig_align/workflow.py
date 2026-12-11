"""End-to-end rigging alignment workflow propagating rule versions across all modules."""

from __future__ import annotations

from typing import Any, Sequence

from truss_rig_align.hoist_grid_intake.facade import HoistGridIntakeService
from truss_rig_align.hoist_grid_intake.schemas import HoistCandidate, IntakePolicy
from truss_rig_align.overload_rank_gate.facade import OverloadRankGateService
from truss_rig_align.overload_rank_gate.schemas import OverloadGateConfig
from truss_rig_align.rig_load_scaler.facade import RigLoadScalerService
from truss_rig_align.rig_load_scaler.schemas import RigScalingConfig
from truss_rig_align.rigging_ver_wal.facade import RiggingVersionWalStore
from truss_rig_align.rigging_ver_wal.schemas import (
    OptimisticLockError,
    RiggingRuleRecord,
)
from truss_rig_align.span_rank_reducer.facade import SpanRankReducerService
from truss_rig_align.span_rank_reducer.schemas import RankFeatureConfig, ShardRankAccumulator
from truss_rig_align.truss_parity_probe.facade import TrussParityProbeService
from truss_rig_align.truss_score_accum.facade import TrussScoreAccumulatorService
from truss_rig_align.truss_score_accum.schemas import ScoreOptimConfig, WeightVector


class RiggingAlignmentWorkflow:
    """Coordinates intake, scaling, fixed-point ranking, gradient steps, gating, and WAL state."""

    def __init__(self, db_path: str = ":memory:") -> None:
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

    def _propagate_rule(self, rule: RiggingRuleRecord, restored_weights: WeightVector | None = None) -> int:
        """Propagate active WAL rule version across all 4 stateful downstream modules."""
        self._scaler.sync_config(RigScalingConfig(rule_version=rule.version))
        self._reducer.sync_config(self._rule_to_rank_config(rule))
        self._gate.sync_config(self._rule_to_gate_config(rule))
        weights = restored_weights or self._rule_to_weights(rule, step=0)
        discarded = self._accum.sync_rule_version(
            new_rule_version=rule.version,
            restored_weights=weights,
        )
        self._live_acc = self._reducer.new_accumulator()
        return discarded

    def submit_batch(
        self,
        batch_key: str,
        candidates: Sequence[HoistCandidate],
        watermark_ts: float,
        expected_version: int | None = None,
        apply_weight_step: bool = True,
    ) -> dict[str, Any]:
        """Execute full batch-numeric alignment pipeline and commit idempotently to WAL."""
        active_rule = self._wal.get_active_rule()
        if expected_version is not None and active_rule.version != expected_version:
            raise OptimisticLockError(
                f"Expected rule version {expected_version}, active version is {active_rule.version}"
            )
        if self._scaler.rule_version != active_rule.version:
            self._propagate_rule(active_rule)

        policy = IntakePolicy(watermark_ts=watermark_ts)
        intake_res = self._intake.ingest_batch(candidates, policy)
        scaled = self._scaler.scale_records(intake_res.active_records)

        batch_acc = self._reducer.new_accumulator()
        self._reducer.add_candidates(batch_acc, scaled.candidates)
        self._reducer.add_candidates(self._live_acc, scaled.candidates)
        summary = self._reducer.finalize_ranking(batch_acc)

        gate_report = self._gate.evaluate_candidates(
            summary.ranked_candidates,
            span_stats=scaled.span_stats,
        )

        self._accum.accumulate_candidates(summary.ranked_candidates)
        step_receipt = self._accum.apply_accumulated_step() if apply_weight_step else None
        weights_dict = self._accum.weights.to_dict()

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
        )
        self._last_watermark_ts = max(self._last_watermark_ts, watermark_ts)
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
        }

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
        res = self._wal.rollback_to_version(
            target_version=target_version,
            expected_version=expected_version,
        )
        restored_weights = None
        if res.restored_checkpoint is not None:
            w = res.restored_checkpoint.weights
            restored_weights = WeightVector(
                weight_fit=float(w["weight_fit"]),
                weight_load_balance=float(w["weight_load_balance"]),
                weight_moment_margin=float(w["weight_moment_margin"]),
                weight_eccentricity_penalty=float(w["weight_eccentricity_penalty"]),
                step=int(w.get("step", res.restored_checkpoint.step)),
                rule_version=res.active_rule.version,
            )
        discarded = self._propagate_rule(res.active_rule, restored_weights=restored_weights)
        payload = res.to_dict()
        payload["discarded_stale_grad_samples"] = discarded
        return payload

    def retract_candidates(
        self,
        batch_key: str,
        candidate_ids: Sequence[str],
        reason: str = "late_shard_correction",
    ) -> dict[str, Any]:
        """Retract late candidates from live fixed-point accumulator and record in WAL."""
        retracted = [
            cid for cid in candidate_ids if self._reducer.retract_candidate(self._live_acc, cid)
        ]
        commit = self._wal.retract_batch(batch_key=batch_key, reason=reason)
        live_summary = self._reducer.finalize_ranking(self._live_acc)
        return {
            "batch_key": commit.batch_key,
            "status": commit.status,
            "retracted_candidate_ids": retracted,
            "live_digest": live_summary.digest,
            "live_candidate_count": live_summary.candidate_count,
        }

    def get_state(self) -> dict[str, Any]:
        """Inspect current active rule version, weights, live digest, and latest checkpoint."""
        active_rule = self._wal.get_active_rule()
        latest_ckpt = self._wal.get_latest_checkpoint(rule_version=active_rule.version)
        live_summary = self._reducer.finalize_ranking(self._live_acc)
        return {
            "active_rule": active_rule.to_dict(),
            "watermark_ts": self._last_watermark_ts,
            "weights": self._accum.weights.to_dict(),
            "discarded_stale_grad_samples": self._accum.discarded_stale_samples,
            "live_accumulator": live_summary.to_dict(),
            "latest_checkpoint": latest_ckpt.to_dict() if latest_ckpt else None,
        }

    def get_audit_log(self, limit: int = 50) -> dict[str, Any]:
        """Return recent WAL audit entries."""
        events = self._wal.list_audit_events(limit=limit)
        return {
            "count": len(events),
            "events": [e.to_dict() for e in events],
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
