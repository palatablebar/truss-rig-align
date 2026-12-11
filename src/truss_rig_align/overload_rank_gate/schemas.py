"""Data contracts for hoist overload quarantine and bounded selection weighting."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class GateStatus(str, Enum):
    """Safety gate disposition for a ranked rigging candidate."""

    APPROVED = "approved"
    QUARANTINED_OVERLOAD = "quarantined_overload"
    QUARANTINED_ECCENTRIC = "quarantined_eccentric"
    QUARANTINED_DRIFT = "quarantined_drift"


@dataclass(frozen=True)
class OverloadGateConfig:
    """Rule-versioned safety envelope and exponential temperature parameters."""

    rule_version: int = 1
    max_utilization_ratio: float = 0.85
    max_eccentricity_ratio: float = 0.25
    drift_z_threshold: float = 3.5
    temperature: float = 1.0


@dataclass(frozen=True)
class WeightedCandidate:
    """Post-gate rigging candidate with safe normalized dispatch probability."""

    candidate_id: str
    span_id: str
    hoist_point_id: str
    rank: int
    aligned_score: float
    selection_weight: float
    utilization_ratio: float
    eccentricity_ratio: float
    status: GateStatus
    reason: str
    rule_version: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize weighted candidate decision."""
        return {
            "candidate_id": self.candidate_id,
            "span_id": self.span_id,
            "hoist_point_id": self.hoist_point_id,
            "rank": self.rank,
            "aligned_score": self.aligned_score,
            "selection_weight": self.selection_weight,
            "utilization_ratio": self.utilization_ratio,
            "eccentricity_ratio": self.eccentricity_ratio,
            "status": self.status.value,
            "reason": self.reason,
            "rule_version": self.rule_version,
        }


@dataclass(frozen=True)
class GateDecisionReport:
    """Summary of approved and quarantined truss candidates for a ranked batch."""

    rule_version: int
    approved: tuple[WeightedCandidate, ...]
    quarantined: tuple[WeightedCandidate, ...]
    weight_sum: float
    max_logit: float
    min_logit: float
    drift_alert: bool
    quarantine_breakdown: dict[str, int] = field(default_factory=dict)

    @property
    def approved_count(self) -> int:
        return len(self.approved)

    @property
    def quarantined_count(self) -> int:
        return len(self.quarantined)

    def to_dict(self) -> dict[str, Any]:
        """Serialize gate evaluation metrics for API and CLI summaries."""
        return {
            "rule_version": self.rule_version,
            "approved_count": self.approved_count,
            "quarantined_count": self.quarantined_count,
            "weight_sum": self.weight_sum,
            "max_logit": self.max_logit,
            "min_logit": self.min_logit,
            "drift_alert": self.drift_alert,
            "quarantine_breakdown": dict(self.quarantine_breakdown),
            "top_approved": [c.to_dict() for c in self.approved[:5]],
        }
