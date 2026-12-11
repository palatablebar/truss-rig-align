"""Data contracts for fixed-point shard accumulation and deterministic span ranking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RankFeatureConfig:
    """Rule-versioned linear scoring weights and fixed-point quantization factor."""

    rule_version: int = 1
    weight_fit: float = 0.45
    weight_load_balance: float = 0.25
    weight_moment_margin: float = 0.20
    weight_eccentricity_penalty: float = 0.10
    scale_factor: int = 1_000_000_000


@dataclass(frozen=True)
class FixedPointEntry:
    """Quantized exact-integer contribution for one active hoist candidate."""

    candidate_id: str
    span_id: str
    hoist_point_id: str
    score_fp: int
    z_load_fp: int
    z_moment_fp: int
    utilization_ratio: float
    eccentricity_ratio: float
    base_fit_score: float
    rule_version: int

    def sort_key(self) -> tuple[int, str, str]:
        """Canonical descending score key with deterministic lexicographic tie-breaks."""
        return (-self.score_fp, self.span_id, self.candidate_id)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the exact integer contribution for durable batch payloads."""
        return {
            "candidate_id": self.candidate_id,
            "span_id": self.span_id,
            "hoist_point_id": self.hoist_point_id,
            "score_fp": self.score_fp,
            "z_load_fp": self.z_load_fp,
            "z_moment_fp": self.z_moment_fp,
            "utilization_ratio": self.utilization_ratio,
            "eccentricity_ratio": self.eccentricity_ratio,
            "base_fit_score": self.base_fit_score,
            "rule_version": self.rule_version,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> FixedPointEntry:
        """Rebuild a fixed-point entry persisted by :meth:`to_dict`."""
        return cls(
            candidate_id=str(payload["candidate_id"]),
            span_id=str(payload["span_id"]),
            hoist_point_id=str(payload["hoist_point_id"]),
            score_fp=int(payload["score_fp"]),
            z_load_fp=int(payload["z_load_fp"]),
            z_moment_fp=int(payload["z_moment_fp"]),
            utilization_ratio=float(payload["utilization_ratio"]),
            eccentricity_ratio=float(payload["eccentricity_ratio"]),
            base_fit_score=float(payload["base_fit_score"]),
            rule_version=int(payload["rule_version"]),
        )


@dataclass
class ShardRankAccumulator:
    """Associative, commutative 10^9 fixed-point accumulator across hoist shards."""

    rule_version: int
    scale_factor: int = 1_000_000_000
    total_score_fp: int = 0
    total_z_load_fp: int = 0
    total_z_moment_fp: int = 0
    record_count: int = 0
    span_score_fp: dict[str, int] = field(default_factory=dict)
    span_counts: dict[str, int] = field(default_factory=dict)
    entries: dict[str, FixedPointEntry] = field(default_factory=dict)
    retracted_ids: set[str] = field(default_factory=set)

    @property
    def sum_score(self) -> float:
        return self.total_score_fp / self.scale_factor

    @property
    def mean_score(self) -> float:
        if self.record_count == 0:
            return 0.0
        return (self.total_score_fp / self.record_count) / self.scale_factor


@dataclass(frozen=True)
class RankedCandidate:
    """Final deterministically ranked hoist rigging candidate."""

    rank: int
    candidate_id: str
    span_id: str
    hoist_point_id: str
    aligned_score: float
    fixed_point_score: int
    utilization_ratio: float
    eccentricity_ratio: float
    z_load: float
    z_moment: float
    base_fit_score: float
    rule_version: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize ranked candidate for JSON responses."""
        return {
            "rank": self.rank,
            "candidate_id": self.candidate_id,
            "span_id": self.span_id,
            "hoist_point_id": self.hoist_point_id,
            "aligned_score": self.aligned_score,
            "fixed_point_score": self.fixed_point_score,
            "utilization_ratio": self.utilization_ratio,
            "eccentricity_ratio": self.eccentricity_ratio,
            "rule_version": self.rule_version,
        }


@dataclass(frozen=True)
class SpanRankSummary:
    """Aggregated ranking report and canonical digest across all active spans."""

    rule_version: int
    candidate_count: int
    sum_aligned_score: float
    mean_aligned_score: float
    span_means: dict[str, float]
    ranked_candidates: tuple[RankedCandidate, ...]
    digest: str
    retracted_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary payload for checkpoints and API responses."""
        return {
            "rule_version": self.rule_version,
            "candidate_count": self.candidate_count,
            "sum_aligned_score": self.sum_aligned_score,
            "mean_aligned_score": self.mean_aligned_score,
            "span_means": dict(self.span_means),
            "top_candidate_ids": [c.candidate_id for c in self.ranked_candidates[:5]],
            "digest": self.digest,
            "retracted_count": self.retracted_count,
        }
