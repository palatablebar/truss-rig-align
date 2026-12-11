"""Fixed-point shard reduction, retraction, and canonical tie-broken ranking."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, getcontext
import hashlib
from typing import Iterable

from truss_rig_align.rig_load_scaler.schemas import ScaledCandidate

from .schemas import (
    FixedPointEntry,
    RankFeatureConfig,
    RankedCandidate,
    ShardRankAccumulator,
    SpanRankSummary,
)

FIXED_POINT_SCALE = 1_000_000_000
_QUANT_CONTEXT_PREC = 34


def _quantize_fixed(value: Decimal, scale: int) -> int:
    """Deterministically quantize a Decimal scalar to exact integer fixed-point units."""
    getcontext().prec = _QUANT_CONTEXT_PREC
    scaled = (value * Decimal(scale)).quantize(Decimal("1"), rounding=ROUND_HALF_EVEN)
    return int(scaled)


class SpanRankReducerService:
    """Accumulates quantized truss-rigging rank scores with five-mode numerical parity."""

    def __init__(self, config: RankFeatureConfig | None = None) -> None:
        self._config = config or RankFeatureConfig()

    @property
    def config(self) -> RankFeatureConfig:
        return self._config

    def sync_config(self, config: RankFeatureConfig) -> None:
        """Switch active ranking weights and rule version."""
        self._config = config

    def new_accumulator(self) -> ShardRankAccumulator:
        """Create an empty fixed-point accumulator bound to the active rule version."""
        return ShardRankAccumulator(
            rule_version=self._config.rule_version,
            scale_factor=self._config.scale_factor,
        )

    def quantize_candidate(self, candidate: ScaledCandidate) -> FixedPointEntry:
        """Compute exact fixed-point composite ranking score for one scaled candidate."""
        if candidate.rule_version != self._config.rule_version:
            raise ValueError(
                f"Candidate rule version {candidate.rule_version} != reducer version {self._config.rule_version}"
            )
        getcontext().prec = _QUANT_CONTEXT_PREC
        fit = Decimal.from_float(candidate.base_fit_score)
        z_load = Decimal.from_float(candidate.z_load)
        z_moment = Decimal.from_float(candidate.z_moment)
        ecc = Decimal.from_float(candidate.eccentricity_ratio)

        w_fit = Decimal.from_float(self._config.weight_fit)
        w_load = Decimal.from_float(self._config.weight_load_balance)
        w_mom = Decimal.from_float(self._config.weight_moment_margin)
        w_ecc = Decimal.from_float(self._config.weight_eccentricity_penalty)

        # Higher fit is preferred; deviations in load/moment and eccentricity penalize score.
        composite = (
            w_fit * fit
            - w_load * abs(z_load)
            - w_mom * abs(z_moment)
            - w_ecc * ecc
        )
        scale = self._config.scale_factor
        return FixedPointEntry(
            candidate_id=candidate.candidate_id,
            span_id=candidate.span_id,
            hoist_point_id=candidate.hoist_point_id,
            score_fp=_quantize_fixed(composite, scale),
            z_load_fp=_quantize_fixed(z_load, scale),
            z_moment_fp=_quantize_fixed(z_moment, scale),
            utilization_ratio=candidate.utilization_ratio,
            eccentricity_ratio=candidate.eccentricity_ratio,
            base_fit_score=candidate.base_fit_score,
            rule_version=self._config.rule_version,
        )

    def add_candidates(
        self,
        acc: ShardRankAccumulator,
        candidates: Iterable[ScaledCandidate],
    ) -> ShardRankAccumulator:
        """Fold one or more scaled candidates into an existing fixed-point accumulator."""
        if acc.rule_version != self._config.rule_version:
            raise ValueError(
                f"Accumulator version {acc.rule_version} != reducer version {self._config.rule_version}"
            )
        for cand in candidates:
            if cand.candidate_id in acc.entries:
                self.retract_candidate(acc, cand.candidate_id)
            entry = self.quantize_candidate(cand)
            acc.entries[entry.candidate_id] = entry
            acc.retracted_ids.discard(entry.candidate_id)
            acc.total_score_fp += entry.score_fp
            acc.total_z_load_fp += entry.z_load_fp
            acc.total_z_moment_fp += entry.z_moment_fp
            acc.record_count += 1
            acc.span_score_fp[entry.span_id] = acc.span_score_fp.get(entry.span_id, 0) + entry.score_fp
            acc.span_counts[entry.span_id] = acc.span_counts.get(entry.span_id, 0) + 1
        return acc

    def add_entries(
        self,
        acc: ShardRankAccumulator,
        entries: Iterable[FixedPointEntry],
    ) -> ShardRankAccumulator:
        """Fold already-quantized entries into an accumulator without re-quantizing.

        Used for durable replay/restore where the exact integer contributions must be
        bit-identical to the values produced at commit time.
        """
        if acc.rule_version != self._config.rule_version:
            raise ValueError(
                f"Accumulator version {acc.rule_version} != reducer version {self._config.rule_version}"
            )
        for entry in entries:
            if entry.rule_version != acc.rule_version:
                raise ValueError(
                    f"Entry version {entry.rule_version} != accumulator version {acc.rule_version}"
                )
            if entry.candidate_id in acc.entries:
                self.retract_candidate(acc, entry.candidate_id)
            acc.entries[entry.candidate_id] = entry
            acc.retracted_ids.discard(entry.candidate_id)
            acc.total_score_fp += entry.score_fp
            acc.total_z_load_fp += entry.z_load_fp
            acc.total_z_moment_fp += entry.z_moment_fp
            acc.record_count += 1
            acc.span_score_fp[entry.span_id] = acc.span_score_fp.get(entry.span_id, 0) + entry.score_fp
            acc.span_counts[entry.span_id] = acc.span_counts.get(entry.span_id, 0) + 1
        return acc

    def retract_candidate(self, acc: ShardRankAccumulator, candidate_id: str) -> bool:
        """Exact fixed-point subtraction for late candidate retraction."""
        entry = acc.entries.pop(candidate_id, None)
        if entry is None:
            return False
        self._subtract_entry(acc, entry)
        acc.retracted_ids.add(candidate_id)
        return True

    def retract_many(
        self,
        acc: ShardRankAccumulator,
        candidate_ids: Iterable[str],
    ) -> list[str]:
        """Retract any candidates that are still live and return the ones actually removed."""
        removed: list[str] = []
        for cid in candidate_ids:
            if self.retract_candidate(acc, cid):
                removed.append(cid)
        return removed

    @staticmethod
    def _subtract_entry(acc: ShardRankAccumulator, entry: FixedPointEntry) -> None:
        acc.total_score_fp -= entry.score_fp
        acc.total_z_load_fp -= entry.z_load_fp
        acc.total_z_moment_fp -= entry.z_moment_fp
        acc.record_count -= 1
        span_total = acc.span_score_fp.get(entry.span_id, 0) - entry.score_fp
        span_cnt = acc.span_counts.get(entry.span_id, 0) - 1
        if span_cnt <= 0:
            acc.span_score_fp.pop(entry.span_id, None)
            acc.span_counts.pop(entry.span_id, None)
        else:
            acc.span_score_fp[entry.span_id] = span_total
            acc.span_counts[entry.span_id] = span_cnt

    def merge_accumulators(
        self,
        accumulators: Iterable[ShardRankAccumulator],
    ) -> ShardRankAccumulator:
        """Associative, commutative shard merge enforcing identical rule versions."""
        merged = self.new_accumulator()
        for shard in accumulators:
            if shard.rule_version != merged.rule_version:
                raise ValueError(
                    f"Shard version {shard.rule_version} != active version {merged.rule_version}"
                )
            if shard.scale_factor != merged.scale_factor:
                raise ValueError("Mismatched fixed-point scale_factor across shards")
            for cid, entry in shard.entries.items():
                if cid in merged.entries:
                    self.retract_candidate(merged, cid)
                merged.entries[cid] = entry
                merged.total_score_fp += entry.score_fp
                merged.total_z_load_fp += entry.z_load_fp
                merged.total_z_moment_fp += entry.z_moment_fp
                merged.record_count += 1
                merged.span_score_fp[entry.span_id] = (
                    merged.span_score_fp.get(entry.span_id, 0) + entry.score_fp
                )
                merged.span_counts[entry.span_id] = merged.span_counts.get(entry.span_id, 0) + 1
            merged.retracted_ids.update(shard.retracted_ids - set(merged.entries.keys()))
        return merged

    def finalize_ranking(self, acc: ShardRankAccumulator) -> SpanRankSummary:
        """Produce deterministic tie-broken ranked list and canonical SHA-256 digest."""
        sorted_entries = sorted(acc.entries.values(), key=lambda e: e.sort_key())
        scale = acc.scale_factor
        ranked: list[RankedCandidate] = []
        hasher = hashlib.sha256()
        hasher.update(f"v={acc.rule_version};n={acc.record_count};sum={acc.total_score_fp}".encode("utf-8"))

        for idx, entry in enumerate(sorted_entries, start=1):
            ranked.append(
                RankedCandidate(
                    rank=idx,
                    candidate_id=entry.candidate_id,
                    span_id=entry.span_id,
                    hoist_point_id=entry.hoist_point_id,
                    aligned_score=entry.score_fp / scale,
                    fixed_point_score=entry.score_fp,
                    utilization_ratio=entry.utilization_ratio,
                    eccentricity_ratio=entry.eccentricity_ratio,
                    z_load=entry.z_load_fp / scale,
                    z_moment=entry.z_moment_fp / scale,
                    base_fit_score=entry.base_fit_score,
                    rule_version=entry.rule_version,
                )
            )
            hasher.update(
                f"|{idx}:{entry.span_id}:{entry.candidate_id}:{entry.score_fp}".encode("utf-8")
            )

        span_means = {
            sid: (acc.span_score_fp[sid] / cnt) / scale
            for sid, cnt in sorted(acc.span_counts.items())
            if cnt > 0
        }
        return SpanRankSummary(
            rule_version=acc.rule_version,
            candidate_count=acc.record_count,
            sum_aligned_score=acc.sum_score,
            mean_aligned_score=acc.mean_score,
            span_means=span_means,
            ranked_candidates=tuple(ranked),
            digest=hasher.hexdigest()[:24],
            retracted_count=len(acc.retracted_ids),
        )
