"""Typed contracts and error types for the rigging rule-version WAL store."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


class OptimisticLockError(RuntimeError):
    """Raised when a rule mutation observes a stale expected version."""


class IdempotencyConflictError(ValueError):
    """Raised when an existing batch key is replayed with a mismatched digest."""


@dataclass(frozen=True)
class RiggingRuleRecord:
    """Versioned stage-truss safety and ranking weight configuration."""

    version: int
    label: str
    max_utilization_ratio: float
    max_eccentricity_ratio: float
    weight_fit: float
    weight_load_balance: float
    weight_moment_margin: float
    weight_eccentricity_penalty: float
    is_active: bool = True
    created_ts: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BatchCommitRecord:
    """Committed batch receipt persisted in hoist_commits."""

    batch_key: str
    rule_version: int
    watermark_ts: float
    active_count: int
    quarantined_count: int
    state_digest: str
    status: str = "committed"
    idempotent_replay: bool = False
    created_ts: float = 0.0
    epoch: int = 1
    applied_step: bool = True
    fully_retracted: bool = False
    tombstone: bool = False
    resolved: bool = False
    request_digest: str = ""
    entries: tuple[dict[str, Any], ...] = ()
    retracted_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["entries"] = [dict(e) for e in self.entries]
        data["retracted_ids"] = list(self.retracted_ids)
        return data


@dataclass(frozen=True)
class RankCheckpoint:
    """Durable ranking state snapshot bound to a rule version and batch key."""

    checkpoint_id: int
    rule_version: int
    batch_key: str
    step: int
    weights: dict[str, float]
    summary: dict[str, Any]
    digest: str
    is_valid: bool = True
    created_ts: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AuditEventRecord:
    """Append-only WAL audit entry for version switches, commits, and retractions."""

    event_id: int
    event_type: str
    rule_version: int
    batch_key: str
    detail: dict[str, Any] = field(default_factory=dict)
    created_ts: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RollbackResult:
    """Outcome of rolling back to a prior safety rule version."""

    previous_version: int
    active_rule: RiggingRuleRecord
    invalidated_checkpoints: int
    restored_checkpoint: RankCheckpoint | None
    restored_weights: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "previous_version": self.previous_version,
            "active_rule": self.active_rule.to_dict(),
            "invalidated_checkpoints": self.invalidated_checkpoints,
            "restored_checkpoint": (
                self.restored_checkpoint.to_dict() if self.restored_checkpoint else None
            ),
        }


@dataclass(frozen=True)
class RankPublication:
    """Durable audit evidence for a recommendation publish/defer decision."""

    publication_id: int
    rule_version: int
    decision: str
    reason: str
    digest: str
    candidate_count: int
    metrics: dict[str, Any] = field(default_factory=dict)
    created_ts: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "publication_id": self.publication_id,
            "rule_version": self.rule_version,
            "decision": self.decision,
            "reason": self.reason,
            "digest": self.digest,
            "candidate_count": self.candidate_count,
            "metrics": dict(self.metrics),
            "created_ts": self.created_ts,
        }


@dataclass(frozen=True)
class LiveStateAnchor:
    """Rule-change epoch anchor used to rebuild the live recommendation after restart."""

    epoch: int
    base_weights: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"epoch": self.epoch, "base_weights": dict(self.base_weights)}
