"""Pure-stdlib HTTP JSON API for truss rigging alignment and versioned checkpoints."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import parse_qs, urlparse

from truss_rig_align.hoist_grid_intake.schemas import HoistCandidate
from truss_rig_align.rigging_ver_wal.schemas import (
    IdempotencyConflictError,
    OptimisticLockError,
)
from truss_rig_align.workflow import RiggingAlignmentWorkflow

API_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active rule version check"},
    {"method": "GET", "path": "/routes", "summary": "List available JSON API endpoints"},
    {
        "method": "POST",
        "path": "/api/v1/rigging/rank-batches",
        "summary": "Submit a hoist rigging candidate batch for aligned ranking and WAL commit",
    },
    {
        "method": "GET",
        "path": "/api/v1/rigging/state",
        "summary": "Inspect active rule version, weights, live accumulator, and checkpoint",
    },
    {
        "method": "GET",
        "path": "/api/v1/rigging/audit",
        "summary": "List recent WAL audit log events",
    },
    {
        "method": "POST",
        "path": "/api/v1/rigging/rules",
        "summary": "Publish a new active rigging safety rule version with optimistic locking",
    },
    {
        "method": "POST",
        "path": "/api/v1/rigging/rollback",
        "summary": "Roll back to an earlier rule version and isolate stale accumulators",
    },
    {
        "method": "POST",
        "path": "/api/v1/rigging/retract",
        "summary": "Retract late hoist candidates and mark batch retracted in WAL",
    },
    {
        "method": "GET",
        "path": "/api/v1/rigging/board",
        "summary": "Inspect the live recommendation board and publish/defer evidence",
    },
    {
        "method": "GET",
        "path": "/api/v1/rigging/publications",
        "summary": "List durable board publish/defer decisions with budget metrics",
    },
)


class RiggingAPIRouter:
    """Framework-free JSON request dispatcher backed by RiggingAlignmentWorkflow."""

    def __init__(self, workflow: RiggingAlignmentWorkflow) -> None:
        self._workflow = workflow

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        """Route one HTTP method + path + JSON body into (status_code, response_dict)."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        upper_method = method.upper()

        try:
            if upper_method == "GET" and path == "/healthz":
                state = self._workflow.get_state()
                return (
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "service": "truss-rig-align",
                        "active_rule_version": state["active_rule"]["version"],
                    },
                )
            if upper_method == "GET" and path == "/routes":
                return (HTTPStatus.OK, {"routes": list(API_ROUTES)})
            if upper_method == "GET" and path == "/api/v1/rigging/state":
                return (HTTPStatus.OK, self._workflow.get_state())
            if upper_method == "GET" and path == "/api/v1/rigging/audit":
                limit_str = query.get("limit", ["50"])[0]
                limit = max(1, min(500, int(limit_str)))
                return (HTTPStatus.OK, self._workflow.get_audit_log(limit=limit))
            if upper_method == "GET" and path == "/api/v1/rigging/board":
                state = self._workflow.get_state()
                return (
                    HTTPStatus.OK,
                    {
                        "rule_version": state["active_rule"]["version"],
                        "board": state["live_board"],
                        "latest_publication": state["latest_publication"],
                        "pending_fault_retractions": state["pending_fault_retractions"],
                        "publish_policy": state["publish_policy"],
                    },
                )
            if upper_method == "GET" and path == "/api/v1/rigging/publications":
                limit_str = query.get("limit", ["50"])[0]
                limit = max(1, min(500, int(limit_str)))
                return (HTTPStatus.OK, self._workflow.get_publications(limit=limit))

            if upper_method == "POST":
                payload = self._decode_json_body(body_bytes)
                if path == "/api/v1/rigging/rank-batches":
                    return (HTTPStatus.OK, self._handle_rank_batches(payload))
                if path == "/api/v1/rigging/rules":
                    return (HTTPStatus.OK, self._handle_publish_rule(payload))
                if path == "/api/v1/rigging/rollback":
                    return (HTTPStatus.OK, self._handle_rollback(payload))
                if path == "/api/v1/rigging/retract":
                    return (HTTPStatus.OK, self._handle_retract(payload))

            return (
                HTTPStatus.NOT_FOUND,
                {"error": "not_found", "path": path, "method": upper_method},
            )
        except (OptimisticLockError, IdempotencyConflictError) as exc:
            return (HTTPStatus.CONFLICT, {"error": "conflict", "message": str(exc)})
        except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
            return (HTTPStatus.BAD_REQUEST, {"error": "bad_request", "message": str(exc)})

    @staticmethod
    def _decode_json_body(body_bytes: bytes) -> dict[str, Any]:
        if not body_bytes:
            return {}
        decoded = json.loads(body_bytes.decode("utf-8"))
        if not isinstance(decoded, dict):
            raise ValueError("JSON request payload must be an object")
        return decoded

    def _handle_rank_batches(self, payload: dict[str, Any]) -> dict[str, Any]:
        batch_key = str(payload["batch_key"])
        watermark_ts = float(payload["watermark_ts"])
        raw_candidates = payload.get("candidates", [])
        if not isinstance(raw_candidates, list):
            raise ValueError("'candidates' must be a list of hoist candidate objects")
        candidates = [HoistCandidate.from_dict(item) for item in raw_candidates]
        expected_ver = payload.get("expected_version")
        apply_step = bool(payload.get("apply_weight_step", True))
        return self._workflow.submit_batch(
            batch_key=batch_key,
            candidates=candidates,
            watermark_ts=watermark_ts,
            expected_version=int(expected_ver) if expected_ver is not None else None,
            apply_weight_step=apply_step,
        )

    def _handle_publish_rule(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._workflow.publish_new_rule(
            expected_version=int(payload["expected_version"]),
            label=str(payload["label"]),
            max_utilization_ratio=float(payload["max_utilization_ratio"]),
            max_eccentricity_ratio=float(payload["max_eccentricity_ratio"]),
            weight_fit=float(payload["weight_fit"]),
            weight_load_balance=float(payload["weight_load_balance"]),
            weight_moment_margin=float(payload["weight_moment_margin"]),
            weight_eccentricity_penalty=float(payload["weight_eccentricity_penalty"]),
        )

    def _handle_rollback(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._workflow.rollback_rule_version(
            target_version=int(payload["target_version"]),
            expected_version=int(payload["expected_version"]),
        )

    def _handle_retract(self, payload: dict[str, Any]) -> dict[str, Any]:
        batch_key = str(payload["batch_key"])
        raw_ids = payload.get("candidate_ids")
        if raw_ids is not None and not isinstance(raw_ids, list):
            raise ValueError("'candidate_ids' must be a list of strings when provided")
        reason = str(payload.get("reason", "late_shard_correction"))
        return self._workflow.retract_candidates(
            batch_key=batch_key,
            candidate_ids=None if raw_ids is None else [str(cid) for cid in raw_ids],
            reason=reason,
        )


def create_http_server(
    host: str,
    port: int,
    workflow: RiggingAlignmentWorkflow,
) -> ThreadingHTTPServer:
    """Instantiate a ThreadingHTTPServer bound to the given workflow router."""
    router = RiggingAPIRouter(workflow)

    class _RiggingRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
            self.send_response(int(status_code))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            status, body = router.dispatch("GET", self.path)
            self._send_json(status, body)

        def do_POST(self) -> None:
            content_len = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(content_len) if content_len > 0 else b""
            status, body = router.dispatch("POST", self.path, raw)
            self._send_json(status, body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return ThreadingHTTPServer((host, port), _RiggingRequestHandler)
