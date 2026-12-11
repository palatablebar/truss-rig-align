"""Shifted-center moment calculation and safe standardization for truss loads."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal, getcontext
import math
from typing import Iterable, Mapping, Sequence

from truss_rig_align.hoist_grid_intake.schemas import ActiveHoistRecord

from .schemas import (
    RigScalingConfig,
    ScaledBatchResult,
    ScaledCandidate,
    SpanLoadStats,
)

# High-precision decimal context prevents cancellation at large baseline offsets.
_DECIMAL_PRECISION = 34


def _shifted_moments(
    values: Sequence[float], variance_floor: float
) -> tuple[float, float, float, float, float, float, bool]:
    """Compute (anchor, mean_shift, mean, sum_sq, variance, std, is_zero_var) without cancellation."""
    count = len(values)
    if count == 0:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True)
    getcontext().prec = _DECIMAL_PRECISION
    sorted_vals = sorted(values)
    anchor_dec = Decimal.from_float(sorted_vals[0])
    shifted = [Decimal.from_float(v) - anchor_dec for v in sorted_vals]
    count_dec = Decimal(count)
    mean_shift = sum(shifted, Decimal(0)) / count_dec
    sum_sq_dec = sum((d - mean_shift) * (d - mean_shift) for d in shifted)
    var_dec = sum_sq_dec / count_dec

    mean_val = float(anchor_dec + mean_shift)
    sum_sq_val = float(sum_sq_dec)
    var_val = float(var_dec)
    if var_val <= variance_floor:
        return (float(anchor_dec), float(mean_shift), mean_val, 0.0, 0.0, 0.0, True)
    std_val = math.sqrt(var_val)
    return (float(anchor_dec), float(mean_shift), mean_val, sum_sq_val, var_val, std_val, False)


class RigLoadScalerService:
    """Computes shift-invariant span load statistics and standardized candidates."""

    def __init__(self, config: RigScalingConfig | None = None) -> None:
        self._config = config or RigScalingConfig()

    @property
    def rule_version(self) -> int:
        return self._config.rule_version

    def sync_config(self, config: RigScalingConfig) -> None:
        """Update active rule-version scaling parameters."""
        self._config = config

    def compute_span_stats(
        self,
        records: Iterable[ActiveHoistRecord],
        known_spans: Iterable[str] = (),
    ) -> tuple[dict[str, SpanLoadStats], tuple[str, ...]]:
        """Compute per-span load and bending-moment moments with empty-bucket guards."""
        grouped: dict[str, list[ActiveHoistRecord]] = defaultdict(list)
        for rec in records:
            grouped[rec.span_id].append(rec)

        all_spans = sorted(set(grouped.keys()) | set(known_spans))
        stats_map: dict[str, SpanLoadStats] = {}
        empty_spans: list[str] = []

        for span_id in all_spans:
            items = grouped.get(span_id, [])
            if not items:
                empty_spans.append(span_id)
                stats_map[span_id] = SpanLoadStats(
                    span_id=span_id,
                    active_count=0,
                    anchor_load_kn=0.0,
                    mean_shift_load_kn=0.0,
                    mean_load_kn=0.0,
                    sum_sq_load=0.0,
                    variance_load=0.0,
                    std_load_kn=0.0,
                    anchor_moment_knm=0.0,
                    mean_shift_moment_knm=0.0,
                    mean_moment_knm=0.0,
                    sum_sq_moment=0.0,
                    variance_moment=0.0,
                    std_moment_knm=0.0,
                    zero_variance_load=True,
                    zero_variance_moment=True,
                    rule_version=self._config.rule_version,
                )
                continue

            loads = [r.dead_load_kn for r in items]
            moments = [r.bending_moment_knm for r in items]
            a_l, ms_l, m_l, ss_l, v_l, s_l, zv_l = _shifted_moments(loads, self._config.variance_floor)
            a_m, ms_m, m_m, ss_m, v_m, s_m, zv_m = _shifted_moments(moments, self._config.variance_floor)
            stats_map[span_id] = SpanLoadStats(
                span_id=span_id,
                active_count=len(items),
                anchor_load_kn=a_l,
                mean_shift_load_kn=ms_l,
                mean_load_kn=m_l,
                sum_sq_load=ss_l,
                variance_load=v_l,
                std_load_kn=s_l,
                anchor_moment_knm=a_m,
                mean_shift_moment_knm=ms_m,
                mean_moment_knm=m_m,
                sum_sq_moment=ss_m,
                variance_moment=v_m,
                std_moment_knm=s_m,
                zero_variance_load=zv_l,
                zero_variance_moment=zv_m,
                rule_version=self._config.rule_version,
            )

        return stats_map, tuple(empty_spans)

    def merge_span_stats(
        self,
        left: SpanLoadStats,
        right: SpanLoadStats,
    ) -> SpanLoadStats:
        """Exact parallel merge of two shard SpanLoadStats for the same span and rule."""
        if left.span_id != right.span_id:
            raise ValueError(f"Cannot merge different spans: {left.span_id} vs {right.span_id}")
        if left.rule_version != right.rule_version:
            raise ValueError(
                f"Cannot merge mismatched rule versions: {left.rule_version} vs {right.rule_version}"
            )
        if left.active_count == 0:
            return right
        if right.active_count == 0:
            return left

        getcontext().prec = _DECIMAL_PRECISION
        na = Decimal(left.active_count)
        nb = Decimal(right.active_count)
        n_total = na + nb

        def _combine(
            anchor_a: float, shift_a: float, ss_a: float,
            anchor_b: float, shift_b: float, ss_b: float,
        ) -> tuple[float, float, float, float, float, float, bool]:
            anchor_c = min(anchor_a, anchor_b)
            ac_dec = Decimal.from_float(anchor_c)
            rel_a = (Decimal.from_float(anchor_a) - ac_dec) + Decimal.from_float(shift_a)
            rel_b = (Decimal.from_float(anchor_b) - ac_dec) + Decimal.from_float(shift_b)
            delta = rel_b - rel_a
            shift_c = (na * rel_a + nb * rel_b) / n_total
            mean_c = ac_dec + shift_c
            ss_c = Decimal.from_float(ss_a) + Decimal.from_float(ss_b) + delta * delta * (na * nb / n_total)
            var_c = ss_c / n_total
            var_f = float(var_c)
            if var_f <= self._config.variance_floor:
                return (anchor_c, float(shift_c), float(mean_c), 0.0, 0.0, 0.0, True)
            return (anchor_c, float(shift_c), float(mean_c), float(ss_c), var_f, math.sqrt(var_f), False)

        a_l, ms_l, m_l, ss_l, v_l, s_l, zv_l = _combine(
            left.anchor_load_kn, left.mean_shift_load_kn, left.sum_sq_load,
            right.anchor_load_kn, right.mean_shift_load_kn, right.sum_sq_load,
        )
        a_m, ms_m, m_m, ss_m, v_m, s_m, zv_m = _combine(
            left.anchor_moment_knm, left.mean_shift_moment_knm, left.sum_sq_moment,
            right.anchor_moment_knm, right.mean_shift_moment_knm, right.sum_sq_moment,
        )
        return SpanLoadStats(
            span_id=left.span_id,
            active_count=left.active_count + right.active_count,
            anchor_load_kn=a_l,
            mean_shift_load_kn=ms_l,
            mean_load_kn=m_l,
            sum_sq_load=ss_l,
            variance_load=v_l,
            std_load_kn=s_l,
            anchor_moment_knm=a_m,
            mean_shift_moment_knm=ms_m,
            mean_moment_knm=m_m,
            sum_sq_moment=ss_m,
            variance_moment=v_m,
            std_moment_knm=s_m,
            zero_variance_load=zv_l,
            zero_variance_moment=zv_m,
            rule_version=left.rule_version,
        )

    def scale_records(
        self,
        records: Sequence[ActiveHoistRecord],
        external_stats: Mapping[str, SpanLoadStats] | None = None,
        known_spans: Iterable[str] = (),
    ) -> ScaledBatchResult:
        """Standardize active records using either pre-merged or computed span stats."""
        if external_stats is not None:
            stats_map = dict(external_stats)
            empty_spans = tuple(
                sorted(sid for sid, st in stats_map.items() if st.active_count == 0)
            )
        else:
            stats_map, empty_spans = self.compute_span_stats(records, known_spans=known_spans)

        getcontext().prec = _DECIMAL_PRECISION
        scaled: list[ScaledCandidate] = []
        safety = max(1e-6, self._config.capacity_safety_factor)

        for rec in sorted(records, key=lambda r: r.canonical_key()):
            st = stats_map.get(rec.span_id)
            if st is None or st.active_count == 0:
                z_load = 0.0
                z_moment = 0.0
            else:
                if st.zero_variance_load or st.std_load_kn <= 0.0:
                    z_load = 0.0
                else:
                    diff_l = (
                        Decimal.from_float(rec.dead_load_kn)
                        - Decimal.from_float(st.anchor_load_kn)
                        - Decimal.from_float(st.mean_shift_load_kn)
                    )
                    z_load = float(diff_l / Decimal.from_float(st.std_load_kn))
                if st.zero_variance_moment or st.std_moment_knm <= 0.0:
                    z_moment = 0.0
                else:
                    diff_m = (
                        Decimal.from_float(rec.bending_moment_knm)
                        - Decimal.from_float(st.anchor_moment_knm)
                        - Decimal.from_float(st.mean_shift_moment_knm)
                    )
                    z_moment = float(diff_m / Decimal.from_float(st.std_moment_knm))

            utilization = (rec.dead_load_kn * safety) / rec.rated_capacity_kn
            scaled.append(
                ScaledCandidate(
                    candidate_id=rec.candidate_id,
                    span_id=rec.span_id,
                    hoist_point_id=rec.hoist_point_id,
                    event_ts=rec.event_ts,
                    shard_id=rec.shard_id,
                    raw_load_kn=rec.dead_load_kn,
                    raw_moment_knm=rec.bending_moment_knm,
                    z_load=z_load,
                    z_moment=z_moment,
                    utilization_ratio=utilization,
                    eccentricity_ratio=rec.eccentricity_ratio,
                    base_fit_score=rec.rigging_fit_score,
                    rule_version=self._config.rule_version,
                )
            )

        return ScaledBatchResult(
            rule_version=self._config.rule_version,
            candidates=tuple(scaled),
            span_stats=stats_map,
            empty_span_ids=empty_spans,
        )
