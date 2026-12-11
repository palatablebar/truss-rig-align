"""Intake service enforcing causal watermarks, slot masking, and canonical ordering."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from .schemas import (
    ActiveHoistRecord,
    HoistCandidate,
    IntakeBatchResult,
    IntakePolicy,
    SlotStatus,
)


class HoistGridIntakeService:
    """Filters hoist grid batches into deterministic, masked-clean active records."""

    def __init__(self, sentinel_tol: float = 1e-9) -> None:
        self._sentinel_tol = abs(sentinel_tol)

    def _is_sentinel_or_non_finite(self, value: float, sentinel: float) -> bool:
        if not math.isfinite(value):
            return True
        return abs(value - sentinel) <= self._sentinel_tol

    def _is_masked_candidate(self, item: HoistCandidate, policy: IntakePolicy) -> bool:
        if item.is_padding or item.slot_status != SlotStatus.ACTIVE:
            return True
        if not math.isfinite(item.event_ts):
            return True
        if not math.isfinite(item.rated_capacity_kn) or item.rated_capacity_kn < policy.min_valid_capacity_kn:
            return True
        numeric_fields = (
            item.dead_load_kn,
            item.bending_moment_knm,
            item.eccentricity_ratio,
            item.rigging_fit_score,
        )
        return any(
            self._is_sentinel_or_non_finite(val, policy.missing_sentinel)
            for val in numeric_fields
        )

    def ingest_batch(
        self,
        candidates: Iterable[HoistCandidate],
        policy: IntakePolicy,
    ) -> IntakeBatchResult:
        """Apply masking, causal watermark fence, deduplication, and canonical sort."""
        masked_ids: list[str] = []
        future_leaked_ids: list[str] = []
        late_arrival_ids: list[str] = []
        duplicate_dropped_ids: list[str] = []
        dedup_map: dict[tuple[str, str], ActiveHoistRecord] = {}
        late_cutoff = policy.watermark_ts - max(0.0, policy.late_grace_sec)

        for item in candidates:
            if self._is_masked_candidate(item, policy):
                masked_ids.append(item.candidate_id)
                continue
            if item.event_ts > policy.watermark_ts:
                future_leaked_ids.append(item.candidate_id)
                continue

            is_late = item.event_ts < late_cutoff
            record = ActiveHoistRecord(
                candidate_id=item.candidate_id,
                span_id=item.span_id,
                hoist_point_id=item.hoist_point_id,
                event_ts=item.event_ts,
                dead_load_kn=item.dead_load_kn,
                bending_moment_knm=item.bending_moment_knm,
                eccentricity_ratio=item.eccentricity_ratio,
                rigging_fit_score=item.rigging_fit_score,
                rated_capacity_kn=item.rated_capacity_kn,
                shard_id=item.shard_id,
                is_late_arrival=is_late,
            )
            key = (record.span_id, record.candidate_id)
            prev = dedup_map.get(key)
            if prev is None:
                dedup_map[key] = record
                if is_late:
                    late_arrival_ids.append(record.candidate_id)
            else:
                if (record.event_ts, record.hoist_point_id) > (prev.event_ts, prev.hoist_point_id):
                    duplicate_dropped_ids.append(prev.candidate_id)
                    dedup_map[key] = record
                else:
                    duplicate_dropped_ids.append(record.candidate_id)

        ordered = tuple(sorted(dedup_map.values(), key=lambda r: r.canonical_key()))
        return IntakeBatchResult(
            active_records=ordered,
            masked_ids=tuple(sorted(masked_ids)),
            future_leaked_ids=tuple(sorted(future_leaked_ids)),
            late_arrival_ids=tuple(sorted(late_arrival_ids)),
            duplicate_dropped_ids=tuple(sorted(duplicate_dropped_ids)),
            watermark_ts=policy.watermark_ts,
        )

    @staticmethod
    def partition_by_shard(
        records: Sequence[ActiveHoistRecord],
        shard_count: int,
    ) -> list[tuple[ActiveHoistRecord, ...]]:
        """Deterministically partition active records across shard buckets."""
        if shard_count <= 0:
            raise ValueError("shard_count must be positive")
        buckets: list[list[ActiveHoistRecord]] = [[] for _ in range(shard_count)]
        for rec in records:
            slot = sum(ord(ch) for ch in f"{rec.span_id}:{rec.candidate_id}") % shard_count
            buckets[slot].append(rec)
        return [tuple(bucket) for bucket in buckets]

    @staticmethod
    def inject_padding_slots(
        candidates: Sequence[HoistCandidate],
        pad_count: int,
        watermark_ts: float,
    ) -> list[HoistCandidate]:
        """Append explicit maintenance-lockout and padding slots for parity verification."""
        padded = list(candidates)
        for idx in range(pad_count):
            is_lockout = idx % 2 == 1
            padded.append(
                HoistCandidate(
                    candidate_id=f"PAD-SLOT-{idx:04d}",
                    span_id="SPAN-A",
                    hoist_point_id=f"HP-PAD-{idx:02d}",
                    event_ts=watermark_ts - 1.0,
                    dead_load_kn=9.9e8 if is_lockout else -9999.0,
                    bending_moment_knm=8.8e5 if is_lockout else -9999.0,
                    eccentricity_ratio=0.95,
                    rigging_fit_score=999.0,
                    rated_capacity_kn=120.0,
                    slot_status=(
                        SlotStatus.MAINTENANCE_LOCKOUT if is_lockout else SlotStatus.PADDING
                    ),
                    is_padding=not is_lockout,
                    shard_id=f"shard-pad-{idx % 3}",
                )
            )
        return padded
