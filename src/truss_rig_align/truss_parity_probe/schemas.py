"""Typed contracts for five-mode numerical parity checks and streaming benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ParityModeResult:
    """Captured ranking metrics under one execution topology."""

    mode: str
    candidate_count: int
    sum_score: float
    mean_score: float
    top_ids: tuple[str, ...]
    digest: str
    approved_count: int
    weight_sum: float

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["top_ids"] = list(self.top_ids)
        return data


@dataclass(frozen=True)
class ParityReport:
    """Cross-topology numerical alignment report covering five modes plus masks/retraction."""

    passed: bool
    rule_version: int
    max_score_delta: float
    max_weight_delta: float
    rank_order_identical: bool
    digest_identical: bool
    padded_parity_passed: bool
    retraction_parity_passed: bool
    modes: tuple[ParityModeResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "rule_version": self.rule_version,
            "max_score_delta": self.max_score_delta,
            "max_weight_delta": self.max_weight_delta,
            "rank_order_identical": self.rank_order_identical,
            "digest_identical": self.digest_identical,
            "padded_parity_passed": self.padded_parity_passed,
            "retraction_parity_passed": self.retraction_parity_passed,
            "modes": [m.to_dict() for m in self.modes],
        }


@dataclass(frozen=True)
class BenchReport:
    """Throughput, tail latency, and tracemalloc O(N) memory profile."""

    items: int
    batches: int
    elapsed_sec: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_memory_kb: float
    bytes_per_item: float
    memory_bounded_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": self.items,
            "batches": self.batches,
            "elapsed_sec": round(self.elapsed_sec, 6),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p95_batch_ms": round(self.p95_batch_ms, 4),
            "peak_memory_kb": round(self.peak_memory_kb, 2),
            "bytes_per_item": round(self.bytes_per_item, 2),
            "memory_bounded_ok": self.memory_bounded_ok,
        }
