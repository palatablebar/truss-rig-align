"""Typed contracts for shifted-center hoist load and moment standardization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RigScalingConfig:
    """Version-scoped scaling thresholds and numerical stability floors."""

    rule_version: int = 1
    variance_floor: float = 1e-18
    capacity_safety_factor: float = 1.0


@dataclass(frozen=True)
class SpanLoadStats:
    """Shifted-center moment statistics for one lighting truss span."""

    span_id: str
    active_count: int
    anchor_load_kn: float
    mean_shift_load_kn: float
    mean_load_kn: float
    sum_sq_load: float
    variance_load: float
    std_load_kn: float
    anchor_moment_knm: float
    mean_shift_moment_knm: float
    mean_moment_knm: float
    sum_sq_moment: float
    variance_moment: float
    std_moment_knm: float
    zero_variance_load: bool
    zero_variance_moment: bool
    rule_version: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize span statistics for diagnostics and checkpoints."""
        return {
            "span_id": self.span_id,
            "active_count": self.active_count,
            "mean_load_kn": self.mean_load_kn,
            "std_load_kn": self.std_load_kn,
            "mean_moment_knm": self.mean_moment_knm,
            "std_moment_knm": self.std_moment_knm,
            "zero_variance_load": self.zero_variance_load,
            "zero_variance_moment": self.zero_variance_moment,
            "rule_version": self.rule_version,
        }


@dataclass(frozen=True)
class ScaledCandidate:
    """Standardized hoist candidate with exact utilization and shifted z-scores."""

    candidate_id: str
    span_id: str
    hoist_point_id: str
    event_ts: float
    shard_id: str
    raw_load_kn: float
    raw_moment_knm: float
    z_load: float
    z_moment: float
    utilization_ratio: float
    eccentricity_ratio: float
    base_fit_score: float
    rule_version: int

    def canonical_key(self) -> tuple[str, str, float]:
        """Deterministic key used by downstream fixed-point ranking reducers."""
        return (self.span_id, self.candidate_id, self.event_ts)


@dataclass(frozen=True)
class ScaledBatchResult:
    """Standardized candidate stream alongside per-span moment statistics."""

    rule_version: int
    candidates: tuple[ScaledCandidate, ...]
    span_stats: dict[str, SpanLoadStats] = field(default_factory=dict)
    empty_span_ids: tuple[str, ...] = field(default_factory=tuple)

    @property
    def active_count(self) -> int:
        return len(self.candidates)
