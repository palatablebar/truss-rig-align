"""Five-mode alignment probe and bounded-memory streaming benchmark harness."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from truss_rig_align.hoist_grid_intake.facade import HoistGridIntakeService
from truss_rig_align.hoist_grid_intake.schemas import (
    ActiveHoistRecord,
    HoistCandidate,
    IntakePolicy,
    SlotStatus,
)
from truss_rig_align.overload_rank_gate.facade import OverloadRankGateService
from truss_rig_align.overload_rank_gate.schemas import OverloadGateConfig
from truss_rig_align.rig_load_scaler.facade import RigLoadScalerService
from truss_rig_align.rig_load_scaler.schemas import RigScalingConfig, SpanLoadStats
from truss_rig_align.span_rank_reducer.facade import SpanRankReducerService
from truss_rig_align.span_rank_reducer.schemas import RankFeatureConfig

from .schemas import BenchReport, ParityModeResult, ParityReport

_SPAN_NAMES = ("SPAN-FOH", "SPAN-MID", "SPAN-UPSTAGE")


class TrussParityProbeService:
    """Verifies exact numerical parity across topologies and benchmarks O(N) streaming."""

    def __init__(self, rule_version: int = 1) -> None:
        self._rule_version = rule_version
        self._intake = HoistGridIntakeService()
        self._scaler = RigLoadScalerService(RigScalingConfig(rule_version=rule_version))
        self._reducer = SpanRankReducerService(RankFeatureConfig(rule_version=rule_version))
        self._gate = OverloadRankGateService(OverloadGateConfig(rule_version=rule_version))

    @staticmethod
    def build_synthetic_candidates(
        count: int = 36,
        seed: int = 9918,
        watermark_ts: float = 1730000000.0,
        baseline_offset_kn: float = 0.0,
        include_anomalies: bool = True,
    ) -> list[HoistCandidate]:
        """Generate realistic stage-lighting hoist candidates with optional anomalies."""
        rng = random.Random(seed)
        items: list[HoistCandidate] = []
        for idx in range(count):
            span_id = _SPAN_NAMES[idx % len(_SPAN_NAMES)]
            rated = 120.0 + baseline_offset_kn * 1.25
            base_load = baseline_offset_kn + 45.0 + (idx % 9) * 4.5 + rng.uniform(-0.75, 0.75)
            moment = 18.0 + (idx % 7) * 3.1 + rng.uniform(-0.4, 0.4)
            ecc = 0.04 + (idx % 5) * 0.03
            fit = 0.65 + (idx % 6) * 0.06
            ts = watermark_ts - float((idx % 20) * 5 + 1)
            status = SlotStatus.ACTIVE
            is_pad = False

            if include_anomalies and idx == count - 4 and count >= 8:
                # Overload candidate: exceeds 0.85 utilization ratio
                base_load = rated * 0.94
            elif include_anomalies and idx == count - 3 and count >= 8:
                # Eccentric outlier: exceeds 0.25 eccentricity ratio
                ecc = 0.34
            elif include_anomalies and idx == count - 2 and count >= 8:
                # Maintenance lockout slot: must be masked out
                status = SlotStatus.MAINTENANCE_LOCKOUT
                base_load = rated * 1.5
            elif include_anomalies and idx == count - 1 and count >= 8:
                # Future-timestamp telemetry: must be blocked by watermark fence
                ts = watermark_ts + 45.0

            items.append(
                HoistCandidate(
                    candidate_id=f"CAND-{idx:04d}",
                    span_id=span_id,
                    hoist_point_id=f"HP-{span_id[-3:]}-{idx % 12:02d}",
                    event_ts=ts,
                    dead_load_kn=base_load,
                    bending_moment_knm=moment,
                    eccentricity_ratio=ecc,
                    rigging_fit_score=fit,
                    rated_capacity_kn=rated,
                    slot_status=status,
                    is_padding=is_pad,
                    shard_id=f"shard-{idx % 4}",
                )
            )
        return items

    def _run_topology(
        self,
        mode: str,
        active_records: Sequence[ActiveHoistRecord],
        micro_size: int = 3,
        shard_count: int = 4,
    ) -> tuple[ParityModeResult, dict[str, float]]:
        """Execute scaling, fixed-point reduction, and gate weighting in one mode."""
        if mode == "sharded":
            shards = self._intake.partition_by_shard(active_records, shard_count=shard_count)
            merged_stats: dict[str, SpanLoadStats] = {}
            for shard in shards:
                st_map, _ = self._scaler.compute_span_stats(shard)
                for sid, st in st_map.items():
                    if sid in merged_stats:
                        merged_stats[sid] = self._scaler.merge_span_stats(merged_stats[sid], st)
                    else:
                        merged_stats[sid] = st
            shard_accs = []
            for shard in shards:
                scaled_shard = self._scaler.scale_records(shard, external_stats=merged_stats)
                acc = self._reducer.new_accumulator()
                self._reducer.add_candidates(acc, scaled_shard.candidates)
                shard_accs.append(acc)
            final_acc = self._reducer.merge_accumulators(shard_accs)
            span_stats = merged_stats
        else:
            scaled = self._scaler.scale_records(active_records)
            span_stats = scaled.span_stats
            final_acc = self._reducer.new_accumulator()
            cands = list(scaled.candidates)
            if mode == "single":
                for c in cands:
                    self._reducer.add_candidates(final_acc, (c,))
            elif mode == "micro_batch":
                for start in range(0, len(cands), micro_size):
                    self._reducer.add_candidates(final_acc, cands[start : start + micro_size])
            elif mode == "shuffled":
                rng = random.Random(202611)
                rng.shuffle(cands)
                self._reducer.add_candidates(final_acc, cands)
            else:
                self._reducer.add_candidates(final_acc, cands)

        summary = self._reducer.finalize_ranking(final_acc)
        gate_report = self._gate.evaluate_candidates(summary.ranked_candidates, span_stats=span_stats)
        weight_map = {c.candidate_id: c.selection_weight for c in gate_report.approved}
        res = ParityModeResult(
            mode=mode,
            candidate_count=summary.candidate_count,
            sum_score=summary.sum_aligned_score,
            mean_score=summary.mean_aligned_score,
            top_ids=tuple(c.candidate_id for c in summary.ranked_candidates[:10]),
            digest=summary.digest,
            approved_count=gate_report.approved_count,
            weight_sum=gate_report.weight_sum,
        )
        return res, weight_map

    def verify_five_mode_parity(
        self,
        candidates: Sequence[HoistCandidate],
        watermark_ts: float,
    ) -> ParityReport:
        """Verify exact equivalence across single, micro, full, shuffled, sharded, padded, and retract."""
        policy = IntakePolicy(watermark_ts=watermark_ts)
        base_intake = self._intake.ingest_batch(candidates, policy)
        padded_input = self._intake.inject_padding_slots(candidates, pad_count=6, watermark_ts=watermark_ts)
        padded_intake = self._intake.ingest_batch(padded_input, policy)

        mode_names = ("single", "micro_batch", "full_batch", "shuffled", "sharded")
        results: list[ParityModeResult] = []
        weight_maps: list[dict[str, float]] = []
        for mode in mode_names:
            r, wm = self._run_topology(mode, base_intake.active_records)
            results.append(r)
            weight_maps.append(wm)

        ref = results[0]
        ref_weights = weight_maps[0]
        max_score_delta = max(abs(r.sum_score - ref.sum_score) for r in results)
        max_weight_delta = 0.0
        for wm in weight_maps[1:]:
            for cid, w in ref_weights.items():
                max_weight_delta = max(max_weight_delta, abs(wm.get(cid, -1.0) - w))

        rank_identical = all(r.top_ids == ref.top_ids for r in results)
        digest_identical = all(r.digest == ref.digest for r in results)

        padded_res, _ = self._run_topology("full_batch", padded_intake.active_records)
        padded_parity = padded_res.digest == ref.digest and padded_res.sum_score == ref.sum_score

        # Verify late-candidate addition followed by exact fixed-point retraction.
        retract_ok = True
        if base_intake.active_records:
            scaled_base = self._scaler.scale_records(base_intake.active_records)
            acc = self._reducer.new_accumulator()
            self._reducer.add_candidates(acc, scaled_base.candidates)
            extra = HoistCandidate(
                candidate_id="CAND-LATE-RETRACT",
                span_id=base_intake.active_records[0].span_id,
                hoist_point_id="HP-TEMP-99",
                event_ts=watermark_ts - 2.0,
                dead_load_kn=base_intake.active_records[0].dead_load_kn + 1.5,
                bending_moment_knm=base_intake.active_records[0].bending_moment_knm + 0.5,
                eccentricity_ratio=0.05,
                rigging_fit_score=0.91,
                rated_capacity_kn=base_intake.active_records[0].rated_capacity_kn,
            )
            extra_intake = self._intake.ingest_batch((extra,), policy)
            extra_scaled = self._scaler.scale_records(
                extra_intake.active_records,
                external_stats=scaled_base.span_stats,
            )
            self._reducer.add_candidates(acc, extra_scaled.candidates)
            self._reducer.retract_candidate(acc, "CAND-LATE-RETRACT")
            after_retract = self._reducer.finalize_ranking(acc)
            retract_ok = (
                after_retract.digest == ref.digest
                and abs(after_retract.sum_aligned_score - ref.sum_score) == 0.0
            )

        passed = (
            max_score_delta <= 1e-12
            and max_weight_delta <= 1e-12
            and rank_identical
            and digest_identical
            and padded_parity
            and retract_ok
        )
        return ParityReport(
            passed=passed,
            rule_version=self._rule_version,
            max_score_delta=max_score_delta,
            max_weight_delta=max_weight_delta,
            rank_order_identical=rank_identical,
            digest_identical=digest_identical,
            padded_parity_passed=padded_parity,
            retraction_parity_passed=retract_ok,
            modes=tuple(results),
        )

    def run_streaming_benchmark(
        self,
        items: int = 600,
        batches: int = 12,
    ) -> BenchReport:
        """Measure streaming throughput, P95 batch latency, and bounded O(N) peak memory."""
        items = max(12, items)
        batches = max(2, batches)
        batch_size = max(4, items // batches)
        watermark = 1730000000.0
        policy = IntakePolicy(watermark_ts=watermark)

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()

        latencies_ms: list[float] = []
        total_processed = 0
        t_start = time.perf_counter()

        for b_idx in range(batches):
            b_start = time.perf_counter()
            raw_batch = self.build_synthetic_candidates(
                count=batch_size,
                seed=9918 + b_idx,
                watermark_ts=watermark + b_idx,
                include_anomalies=True,
            )
            intake_res = self._intake.ingest_batch(raw_batch, IntakePolicy(watermark_ts=watermark + b_idx))
            scaled = self._scaler.scale_records(intake_res.active_records)
            acc = self._reducer.new_accumulator()
            self._reducer.add_candidates(acc, scaled.candidates)
            summary = self._reducer.finalize_ranking(acc)
            _ = self._gate.evaluate_candidates(summary.ranked_candidates, span_stats=scaled.span_stats)
            total_processed += len(raw_batch)
            latencies_ms.append((time.perf_counter() - b_start) * 1000.0)

        elapsed = max(1e-9, time.perf_counter() - t_start)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

        latencies_ms.sort()
        p95_idx = min(len(latencies_ms) - 1, math.ceil(0.95 * len(latencies_ms)) - 1)
        peak_kb = peak_bytes / 1024.0
        bytes_per_item = peak_bytes / max(1, total_processed)
        # Bounded streaming clears per-batch accumulators, keeping memory comfortably linear.
        memory_bounded_ok = peak_bytes < max(2_000_000, total_processed * 8192)
        return BenchReport(
            items=total_processed,
            batches=batches,
            elapsed_sec=elapsed,
            throughput_items_per_sec=total_processed / elapsed,
            p95_batch_ms=latencies_ms[p95_idx],
            peak_memory_kb=peak_kb,
            bytes_per_item=bytes_per_item,
            memory_bounded_ok=memory_bounded_ok,
        )
