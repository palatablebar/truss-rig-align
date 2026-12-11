"""Safety gate enforcing overload/eccentricity isolation and overflow-safe weights."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from truss_rig_align.rig_load_scaler.schemas import SpanLoadStats
from truss_rig_align.span_rank_reducer.schemas import RankedCandidate

from .schemas import (
    GateDecisionReport,
    GateStatus,
    OverloadGateConfig,
    WeightedCandidate,
)

_MIN_EXP_SHIFT = -700.0


class OverloadRankGateService:
    """Quarantines overloaded or drifting hoist candidates and normalizes weights safely."""

    def __init__(self, config: OverloadGateConfig | None = None) -> None:
        self._config = config or OverloadGateConfig()

    @property
    def config(self) -> OverloadGateConfig:
        return self._config

    def sync_config(self, config: OverloadGateConfig) -> None:
        """Update active safety envelope parameters from the rule store."""
        self._config = config

    def _classify_candidate(self, cand: RankedCandidate) -> tuple[GateStatus, str]:
        if cand.utilization_ratio > self._config.max_utilization_ratio:
            return (
                GateStatus.QUARANTINED_OVERLOAD,
                f"utilization {cand.utilization_ratio:.4f} > limit {self._config.max_utilization_ratio:.4f}",
            )
        if cand.eccentricity_ratio > self._config.max_eccentricity_ratio:
            return (
                GateStatus.QUARANTINED_ECCENTRIC,
                f"eccentricity {cand.eccentricity_ratio:.4f} > limit {self._config.max_eccentricity_ratio:.4f}",
            )
        if (
            abs(cand.z_load) > self._config.drift_z_threshold
            or abs(cand.z_moment) > self._config.drift_z_threshold
        ):
            return (
                GateStatus.QUARANTINED_DRIFT,
                f"load/moment z-drift ({cand.z_load:.3f}, {cand.z_moment:.3f}) exceeds {self._config.drift_z_threshold:.2f}",
            )
        return (GateStatus.APPROVED, "within_safety_envelope")

    @staticmethod
    def compute_safe_weights(scores: Sequence[float], temperature: float = 1.0) -> tuple[float, ...]:
        """Compute overflow/underflow-safe normalized exponential weights."""
        if not scores:
            return ()
        temp = max(1e-9, abs(temperature))
        logits = [s / temp for s in scores]
        max_logit = max(logits)
        shifted_exp = [
            math.exp(max(_MIN_EXP_SHIFT, logit - max_logit))
            for logit in logits
        ]
        denom = math.fsum(shifted_exp)
        if denom <= 0.0 or not math.isfinite(denom):
            uniform = 1.0 / len(scores)
            return tuple(uniform for _ in scores)
        return tuple(val / denom for val in shifted_exp)

    def evaluate_candidates(
        self,
        ranked_candidates: Sequence[RankedCandidate],
        span_stats: Mapping[str, SpanLoadStats] | None = None,
    ) -> GateDecisionReport:
        """Filter candidates by safety envelope and compute bounded dispatch weights."""
        # Canonical order guarantees identical weight sums regardless of caller sequence.
        ordered = sorted(
            ranked_candidates,
            key=lambda c: (-c.fixed_point_score, c.span_id, c.candidate_id),
        )
        approved_raw: list[RankedCandidate] = []
        quarantined_out: list[WeightedCandidate] = []
        breakdown: dict[str, int] = {
            GateStatus.QUARANTINED_OVERLOAD.value: 0,
            GateStatus.QUARANTINED_ECCENTRIC.value: 0,
            GateStatus.QUARANTINED_DRIFT.value: 0,
        }

        for cand in ordered:
            if cand.rule_version != self._config.rule_version:
                raise ValueError(
                    f"Gate rule version {self._config.rule_version} != candidate version {cand.rule_version}"
                )
            status, reason = self._classify_candidate(cand)
            if status == GateStatus.APPROVED:
                approved_raw.append(cand)
            else:
                breakdown[status.value] = breakdown.get(status.value, 0) + 1
                quarantined_out.append(
                    WeightedCandidate(
                        candidate_id=cand.candidate_id,
                        span_id=cand.span_id,
                        hoist_point_id=cand.hoist_point_id,
                        rank=cand.rank,
                        aligned_score=cand.aligned_score,
                        selection_weight=0.0,
                        utilization_ratio=cand.utilization_ratio,
                        eccentricity_ratio=cand.eccentricity_ratio,
                        status=status,
                        reason=reason,
                        rule_version=cand.rule_version,
                    )
                )

        scores = [c.aligned_score for c in approved_raw]
        weights = self.compute_safe_weights(scores, temperature=self._config.temperature)
        temp = max(1e-9, abs(self._config.temperature))
        logits = [s / temp for s in scores]

        approved_out = tuple(
            WeightedCandidate(
                candidate_id=cand.candidate_id,
                span_id=cand.span_id,
                hoist_point_id=cand.hoist_point_id,
                rank=idx,
                aligned_score=cand.aligned_score,
                selection_weight=w,
                utilization_ratio=cand.utilization_ratio,
                eccentricity_ratio=cand.eccentricity_ratio,
                status=GateStatus.APPROVED,
                reason="within_safety_envelope",
                rule_version=cand.rule_version,
            )
            for idx, (cand, w) in enumerate(zip(approved_raw, weights), start=1)
        )

        # Span-level drift alert if any quarantined drift occurred or span std is extreme.
        span_drift = False
        if span_stats:
            for st in span_stats.values():
                if st.active_count > 0 and st.std_moment_knm > 500.0:
                    span_drift = True
                    break
        drift_alert = span_drift or breakdown[GateStatus.QUARANTINED_DRIFT.value] > 0

        return GateDecisionReport(
            rule_version=self._config.rule_version,
            approved=approved_out,
            quarantined=tuple(quarantined_out),
            weight_sum=math.fsum(weights) if weights else 0.0,
            max_logit=max(logits) if logits else 0.0,
            min_logit=min(logits) if logits else 0.0,
            drift_alert=drift_alert,
            quarantine_breakdown=breakdown,
        )
