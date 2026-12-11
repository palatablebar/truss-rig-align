"""Data contracts for stage-lighting hoist grid intake and slot masking."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class SlotStatus(str, Enum):
    """Operational state of a hoist hanging point on a lighting truss span."""

    ACTIVE = "active"
    MAINTENANCE_LOCKOUT = "maintenance_lockout"
    PADDING = "padding"


@dataclass(frozen=True)
class HoistCandidate:
    """Raw truss-rigging candidate observation arriving from a hoist shard."""

    candidate_id: str
    span_id: str
    hoist_point_id: str
    event_ts: float
    dead_load_kn: float
    bending_moment_knm: float
    eccentricity_ratio: float
    rigging_fit_score: float
    rated_capacity_kn: float
    slot_status: SlotStatus = SlotStatus.ACTIVE
    is_padding: bool = False
    shard_id: str = "shard-0"

    def to_dict(self) -> dict[str, Any]:
        """Serialize the raw candidate for stable retransmission digests."""
        return {
            "candidate_id": self.candidate_id,
            "span_id": self.span_id,
            "hoist_point_id": self.hoist_point_id,
            "event_ts": self.event_ts,
            "dead_load_kn": self.dead_load_kn,
            "bending_moment_knm": self.bending_moment_knm,
            "eccentricity_ratio": self.eccentricity_ratio,
            "rigging_fit_score": self.rigging_fit_score,
            "rated_capacity_kn": self.rated_capacity_kn,
            "slot_status": self.slot_status.value,
            "is_padding": self.is_padding,
            "shard_id": self.shard_id,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> HoistCandidate:
        """Construct a candidate record from a JSON-like mapping."""
        raw_status = payload.get("slot_status", SlotStatus.ACTIVE.value)
        status = (
            raw_status
            if isinstance(raw_status, SlotStatus)
            else SlotStatus(str(raw_status))
        )
        return cls(
            candidate_id=str(payload["candidate_id"]),
            span_id=str(payload["span_id"]),
            hoist_point_id=str(payload["hoist_point_id"]),
            event_ts=float(payload["event_ts"]),
            dead_load_kn=float(payload["dead_load_kn"]),
            bending_moment_knm=float(payload["bending_moment_knm"]),
            eccentricity_ratio=float(payload["eccentricity_ratio"]),
            rigging_fit_score=float(payload["rigging_fit_score"]),
            rated_capacity_kn=float(payload["rated_capacity_kn"]),
            slot_status=status,
            is_padding=bool(payload.get("is_padding", False)),
            shard_id=str(payload.get("shard_id", "shard-0")),
        )


@dataclass(frozen=True)
class ActiveHoistRecord:
    """Validated, unmasked hoist candidate ready for numerical scaling."""

    candidate_id: str
    span_id: str
    hoist_point_id: str
    event_ts: float
    dead_load_kn: float
    bending_moment_knm: float
    eccentricity_ratio: float
    rigging_fit_score: float
    rated_capacity_kn: float
    shard_id: str
    is_late_arrival: bool = False

    def canonical_key(self) -> tuple[str, str, float]:
        """Deterministic sort key independent of network or shard arrival order."""
        return (self.span_id, self.candidate_id, self.event_ts)


@dataclass(frozen=True)
class IntakePolicy:
    """Causal watermark fence and missing-sentinel filter configuration."""

    watermark_ts: float
    late_grace_sec: float = 300.0
    missing_sentinel: float = -9999.0
    min_valid_capacity_kn: float = 1e-6


@dataclass(frozen=True)
class IntakeBatchResult:
    """Normalized output after watermark gating, masking, and canonical sort."""

    active_records: tuple[ActiveHoistRecord, ...]
    masked_ids: tuple[str, ...] = field(default_factory=tuple)
    future_leaked_ids: tuple[str, ...] = field(default_factory=tuple)
    late_arrival_ids: tuple[str, ...] = field(default_factory=tuple)
    duplicate_dropped_ids: tuple[str, ...] = field(default_factory=tuple)
    watermark_ts: float = 0.0

    @property
    def active_count(self) -> int:
        return len(self.active_records)

    @property
    def masked_count(self) -> int:
        return len(self.masked_ids)

    def to_summary(self) -> dict[str, Any]:
        """Compact diagnostic summary for API and CLI reporting."""
        return {
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "future_leaked_count": len(self.future_leaked_ids),
            "late_arrival_count": len(self.late_arrival_ids),
            "duplicate_dropped_count": len(self.duplicate_dropped_ids),
            "watermark_ts": self.watermark_ts,
        }
