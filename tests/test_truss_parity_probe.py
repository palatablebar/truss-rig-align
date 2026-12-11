"""Unit tests for truss_parity_probe five-mode equivalence and streaming benchmark."""

from __future__ import annotations

import unittest

from truss_rig_align.truss_parity_probe import TrussParityProbeService


class TestTrussParityProbe(unittest.TestCase):
    """Verify five-mode numerical alignment, high-offset stability, and O(N) benchmark."""

    def setUp(self) -> None:
        self.probe = TrussParityProbeService(rule_version=1)
        self.watermark = 1730002000.0

    def test_five_mode_parity_passes_on_standard_synthetic_dataset(self) -> None:
        candidates = self.probe.build_synthetic_candidates(
            count=32,
            seed=101,
            watermark_ts=self.watermark,
            include_anomalies=True,
        )
        report = self.probe.verify_five_mode_parity(candidates, watermark_ts=self.watermark)
        self.assertTrue(report.passed)
        self.assertEqual(report.max_score_delta, 0.0)
        self.assertLessEqual(report.max_weight_delta, 1e-12)
        self.assertTrue(report.rank_order_identical)
        self.assertTrue(report.digest_identical)
        self.assertTrue(report.padded_parity_passed)
        self.assertTrue(report.retraction_parity_passed)
        self.assertEqual(len(report.modes), 5)

    def test_five_mode_parity_passes_with_billion_scale_load_offset(self) -> None:
        candidates = self.probe.build_synthetic_candidates(
            count=24,
            seed=202,
            watermark_ts=self.watermark,
            baseline_offset_kn=1_000_000_000.0,
            include_anomalies=True,
        )
        report = self.probe.verify_five_mode_parity(candidates, watermark_ts=self.watermark)
        self.assertTrue(report.passed)
        self.assertEqual(report.max_score_delta, 0.0)
        self.assertTrue(report.digest_identical)

    def test_parity_report_handles_empty_candidate_input(self) -> None:
        report = self.probe.verify_five_mode_parity([], watermark_ts=self.watermark)
        self.assertTrue(report.passed)
        self.assertEqual(report.max_score_delta, 0.0)
        self.assertEqual(report.modes[0].candidate_count, 0)

    def test_synthetic_generator_is_deterministic_for_fixed_seed(self) -> None:
        a = self.probe.build_synthetic_candidates(count=12, seed=777, watermark_ts=self.watermark)
        b = self.probe.build_synthetic_candidates(count=12, seed=777, watermark_ts=self.watermark)
        self.assertEqual(a, b)

    def test_streaming_benchmark_reports_positive_throughput_and_bounded_memory(self) -> None:
        bench = self.probe.run_streaming_benchmark(items=120, batches=6)
        self.assertGreaterEqual(bench.items, 120)
        self.assertGreater(bench.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(bench.p95_batch_ms, 0.0)
        self.assertGreater(bench.peak_memory_kb, 0.0)
        self.assertTrue(bench.memory_bounded_ok)

    def test_streaming_memory_scales_linearly_without_quadratic_growth(self) -> None:
        small = self.probe.run_streaming_benchmark(items=60, batches=4)
        larger = self.probe.run_streaming_benchmark(items=240, batches=16)
        self.assertTrue(small.memory_bounded_ok)
        self.assertTrue(larger.memory_bounded_ok)
        # Streaming resets per-batch accumulators so 4x items stays well below 4x peak memory.
        self.assertLess(larger.peak_memory_kb, max(small.peak_memory_kb * 4.5, 512.0))


if __name__ == "__main__":
    unittest.main()
