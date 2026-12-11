"""Command-line interface for demo, bench, fault-replay, and HTTP server."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from truss_rig_align.http_api import create_http_server
from truss_rig_align.truss_parity_probe.facade import TrussParityProbeService
from truss_rig_align.workflow import BoardPublishPolicy, RiggingAlignmentWorkflow


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser for truss_rig_align subcommands."""
    parser = argparse.ArgumentParser(
        prog="truss_rig_align",
        description="Stage-lighting truss rigging hoist alignment and deterministic ranking CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_cmd = sub.add_parser("demo", help="Run synthetic alignment pipeline and parity summary")
    demo_cmd.add_argument("--db-path", default=":memory:", help="SQLite WAL path (default: :memory:)")

    bench_cmd = sub.add_parser("bench", help="Run streaming throughput and tracemalloc O(N) benchmark")
    bench_cmd.add_argument("--items", type=int, default=600, help="Total candidate items to process")
    bench_cmd.add_argument("--batches", type=int, default=12, help="Number of streaming batches")

    fault_cmd = sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Verify five-mode parity, optimistic lock conflict, and rollback isolation",
    )
    fault_cmd.add_argument("--db-path", default=":memory:", help="SQLite WAL path (default: :memory:)")

    serve_cmd = sub.add_parser("serve", help="Start pure-stdlib ThreadingHTTPServer JSON API")
    serve_cmd.add_argument("--host", default="0.0.0.0", help="Bind host address")
    serve_cmd.add_argument("--port", type=int, default=8000, help="Bind TCP port")
    serve_cmd.add_argument("--db-path", default=":memory:", help="SQLite WAL path")

    board_cmd = sub.add_parser(
        "board",
        help="Submit a synthetic live batch and report the publish/defer decision with evidence",
    )
    board_cmd.add_argument("--db-path", default=":memory:", help="SQLite WAL path")
    board_cmd.add_argument("--items", type=int, default=36, help="Synthetic candidate count")
    board_cmd.add_argument("--latency-budget-ms", type=float, default=250.0, help="Publish latency budget")
    board_cmd.add_argument("--max-live-candidates", type=int, default=50_000, help="Live board memory budget")
    board_cmd.add_argument(
        "--allow-publish-with-pending-retractions", action="store_true",
        help="Permit publishing while fault-batch retractions are still unreconciled",
    )
    return parser


def _emit_json(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and execute the selected CLI subcommand."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        wf = RiggingAlignmentWorkflow(db_path=args.db_path)
        try:
            report = wf.run_demo()
            _emit_json(report)
            return 0 if report["parity"]["passed"] else 1
        finally:
            wf.close()

    if args.command == "bench":
        probe = TrussParityProbeService(rule_version=1)
        report = probe.run_streaming_benchmark(items=args.items, batches=args.batches)
        _emit_json(report.to_dict())
        return 0 if report.memory_bounded_ok else 1

    if args.command in ("fault-replay", "fuzz"):
        wf = RiggingAlignmentWorkflow(db_path=args.db_path)
        try:
            report = wf.run_fault_replay()
            _emit_json(report)
            return 0 if report["passed"] else 1
        finally:
            wf.close()

    if args.command == "serve":
        wf = RiggingAlignmentWorkflow(db_path=args.db_path)
        server = create_http_server(args.host, args.port, wf)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return 0
        finally:
            server.server_close()
            wf.close()
        return 0

    if args.command == "board":
        wf = RiggingAlignmentWorkflow(
            db_path=args.db_path,
            publish_policy=BoardPublishPolicy(
                latency_budget_ms=args.latency_budget_ms,
                max_live_candidates=args.max_live_candidates,
                allow_publish_with_pending_retractions=args.allow_publish_with_pending_retractions,
            ),
        )
        try:
            watermark = 1730000000.0
            candidates = TrussParityProbeService().build_synthetic_candidates(
                count=args.items, seed=9918, watermark_ts=watermark, include_anomalies=True
            )
            res = wf.submit_batch("board-cli-batch-001", candidates, watermark_ts=watermark)
            _emit_json(
                {
                    "active_rule_version": res["rule_version"],
                    "decision": res["board"]["decision"],
                    "reason": res["board"]["reason"],
                    "publication": res["board"],
                    "live_candidate_count": wf.get_state()["live_board"]["candidate_count"],
                }
            )
            return 0 if res["board"]["decision"] in ("publish", "defer") else 1
        finally:
            wf.close()

    parser.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
