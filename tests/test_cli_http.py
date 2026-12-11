"""Unit and integration tests for CLI subcommands and pure-stdlib HTTP API."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import threading
import unittest
from urllib.request import urlopen

from truss_rig_align.cli import main as cli_main
from truss_rig_align.http_api import RiggingAPIRouter, create_http_server
from truss_rig_align.workflow import RiggingAlignmentWorkflow


class TestCliAndHttpApi(unittest.TestCase):
    """Verify CLI demo/bench/fault-replay and HTTP routing, state, audit, rollback, 404."""

    def _sample_batch_payload(self, batch_key: str = "http-b1") -> dict:
        return {
            "batch_key": batch_key,
            "watermark_ts": 1730000000.0,
            "candidates": [
                {
                    "candidate_id": "C-01",
                    "span_id": "SPAN-FOH",
                    "hoist_point_id": "HP-01",
                    "event_ts": 1729999990.0,
                    "dead_load_kn": 52.0,
                    "bending_moment_knm": 16.0,
                    "eccentricity_ratio": 0.06,
                    "rigging_fit_score": 0.90,
                    "rated_capacity_kn": 120.0,
                },
                {
                    "candidate_id": "C-02",
                    "span_id": "SPAN-FOH",
                    "hoist_point_id": "HP-02",
                    "event_ts": 1729999992.0,
                    "dead_load_kn": 110.0,
                    "bending_moment_knm": 24.0,
                    "eccentricity_ratio": 0.08,
                    "rigging_fit_score": 0.85,
                    "rated_capacity_kn": 120.0,
                },
            ],
        }

    def test_cli_demo_returns_zero_and_valid_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["demo"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["parity"]["passed"])
        self.assertEqual(data["parity"]["max_score_delta"], 0.0)
        self.assertEqual(data["active_rule_version"], 1)

    def test_cli_bench_outputs_throughput_and_memory_metrics(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["bench", "--items", "120", "--batches", "6"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["memory_bounded_ok"])
        self.assertGreater(data["throughput_items_per_sec"], 0.0)

    def test_cli_fault_replay_and_fuzz_alias_pass(self) -> None:
        for cmd in ("fault-replay", "fuzz"):
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = cli_main([cmd])
            self.assertEqual(code, 0)
            data = json.loads(buf.getvalue())
            self.assertTrue(data["passed"])
            self.assertTrue(data["optimistic_lock_rejected_stale_writer"])
            self.assertEqual(data["rolled_back_to_version"], 1)

    def test_http_router_healthz_routes_and_404(self) -> None:
        wf = RiggingAlignmentWorkflow(db_path=":memory:")
        try:
            router = RiggingAPIRouter(wf)
            code, health = router.dispatch("GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")

            code, routes = router.dispatch("GET", "/routes")
            self.assertEqual(code, 200)
            paths = {r["path"] for r in routes["routes"]}
            self.assertIn("/api/v1/rigging/rank-batches", paths)
            self.assertIn("/api/v1/rigging/rollback", paths)

            code, missing = router.dispatch("GET", "/api/v1/rigging/nonexistent")
            self.assertEqual(code, 404)
            self.assertEqual(missing["error"], "not_found")
        finally:
            wf.close()

    def test_http_router_rank_batch_state_audit_and_retract(self) -> None:
        wf = RiggingAlignmentWorkflow(db_path=":memory:")
        try:
            router = RiggingAPIRouter(wf)
            body = json.dumps(self._sample_batch_payload("http-batch-1")).encode("utf-8")
            code, res = router.dispatch("POST", "/api/v1/rigging/rank-batches", body)
            self.assertEqual(code, 200)
            self.assertEqual(res["gate"]["approved_count"], 1)
            self.assertEqual(res["gate"]["quarantined_count"], 1)

            code, state = router.dispatch("GET", "/api/v1/rigging/state")
            self.assertEqual(code, 200)
            self.assertEqual(state["active_rule"]["version"], 1)
            self.assertIsNotNone(state["latest_checkpoint"])

            code, audit = router.dispatch("GET", "/api/v1/rigging/audit?limit=10")
            self.assertEqual(code, 200)
            self.assertGreaterEqual(audit["count"], 2)

            ret_body = json.dumps(
                {"batch_key": "http-batch-1", "candidate_ids": ["C-01"], "reason": "test_retract"}
            ).encode("utf-8")
            code, ret = router.dispatch("POST", "/api/v1/rigging/retract", ret_body)
            self.assertEqual(code, 200)
            self.assertEqual(ret["status"], "retracted")
            self.assertEqual(ret["retracted_candidate_ids"], ["C-01"])
        finally:
            wf.close()

    def test_http_router_rule_switch_optimistic_lock_conflict_and_rollback(self) -> None:
        wf = RiggingAlignmentWorkflow(db_path=":memory:")
        try:
            router = RiggingAPIRouter(wf)
            pub_payload = json.dumps(
                {
                    "expected_version": 1,
                    "label": "tour-v2",
                    "max_utilization_ratio": 0.78,
                    "max_eccentricity_ratio": 0.20,
                    "weight_fit": 0.50,
                    "weight_load_balance": 0.25,
                    "weight_moment_margin": 0.15,
                    "weight_eccentricity_penalty": 0.10,
                }
            ).encode("utf-8")
            code, pub = router.dispatch("POST", "/api/v1/rigging/rules", pub_payload)
            self.assertEqual(code, 200)
            self.assertEqual(pub["active_rule"]["version"], 2)

            # Replaying with stale expected_version=1 must return HTTP 409 Conflict
            code, conflict = router.dispatch("POST", "/api/v1/rigging/rules", pub_payload)
            self.assertEqual(code, 409)
            self.assertEqual(conflict["error"], "conflict")

            rb_payload = json.dumps({"target_version": 1, "expected_version": 2}).encode("utf-8")
            code, rb = router.dispatch("POST", "/api/v1/rigging/rollback", rb_payload)
            self.assertEqual(code, 200)
            self.assertEqual(rb["active_rule"]["version"], 1)
        finally:
            wf.close()

    def test_live_ephemeral_http_server_healthz_smoke(self) -> None:
        wf = RiggingAlignmentWorkflow(db_path=":memory:")
        server = create_http_server("127.0.0.1", 0, wf)
        port = server.server_address[1]
        thread = threading.Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
            wf.close()


if __name__ == "__main__":
    unittest.main()
