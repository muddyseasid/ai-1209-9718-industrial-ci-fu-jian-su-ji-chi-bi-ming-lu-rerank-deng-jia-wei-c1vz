"""Standard-library HTTP API router and ThreadingHTTPServer wrapper."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
from typing import Any
from urllib.parse import urlparse

from servo_ratio_rank.coordinator import ServoRankCoordinator
from servo_ratio_rank.gear_fragment_session.contracts import FragmentSessionNotFoundError
from servo_ratio_rank.reducer_ckpt_wal.contracts import (
    IdempotencyConflictError,
    OptimisticLockError,
    PolicyLedgerError,
    StalePolicyError,
)

SUPPORTED_ROUTES = (
    "GET /healthz",
    "GET /routes",
    "GET /api/v1/gear/state",
    "POST /api/v1/gear/batches",
    "POST /api/v1/gear/policies/rollback",
    "GET /api/v1/gear/audit",
    "POST /api/v1/gear/fragment-sessions",
    "GET /api/v1/gear/fragment-sessions",
    "GET /api/v1/gear/fragment-sessions/{session_id}",
    "POST /api/v1/gear/fragment-sessions/{session_id}/fragments",
    "POST /api/v1/gear/fragment-sessions/{session_id}/refresh",
    "POST /api/v1/gear/fragment-sessions/{session_id}/commit",
    "POST /api/v1/gear/fragments",
    "POST /api/v1/gear/sessions",
    "GET /api/v1/gear/sessions",
    "GET /api/v1/gear/sessions/{session_id}",
    "POST /api/v1/gear/sessions/{session_id}/fragments",
    "POST /api/v1/gear/sessions/{session_id}/refresh",
    "POST /api/v1/gear/rank",
)

_FRAGMENT_SESSION_RE = re.compile(r"^/api/v1/gear/fragment-sessions/([^/]+)$")
_FRAGMENT_UPLOAD_RE = re.compile(r"^/api/v1/gear/fragment-sessions/([^/]+)/fragments$")
_FRAGMENT_REFRESH_RE = re.compile(r"^/api/v1/gear/fragment-sessions/([^/]+)/refresh$")
_FRAGMENT_COMMIT_RE = re.compile(r"^/api/v1/gear/fragment-sessions/([^/]+)/commit$")
_SESSION_RE = re.compile(r"^/api/v1/gear/sessions/([^/]+)$")
_SESSION_UPLOAD_RE = re.compile(r"^/api/v1/gear/sessions/([^/]+)/fragments$")
_SESSION_REFRESH_RE = re.compile(r"^/api/v1/gear/sessions/([^/]+)/refresh$")
_BATCH_FRAGMENT_UPLOAD_RE = re.compile(r"^/api/v1/gear/batches/([^/]+)/fragments$")
_BATCH_FRAGMENT_REFRESH_RE = re.compile(r"^/api/v1/gear/batches/([^/]+)/refresh$")


class ServoApiRouter:
    """Testable HTTP request router backed by ServoRankCoordinator."""

    def __init__(self, coordinator: ServoRankCoordinator) -> None:
        self.coordinator = coordinator

    def dispatch(self, method: str, raw_path: str, body: bytes | None = None) -> tuple[int, dict[str, Any]]:
        """Route an HTTP request and return (status_code, json_payload)."""
        path = urlparse(raw_path).path
        verb = method.upper()

        try:
            if verb == "GET" and path == "/healthz":
                state = self.coordinator.get_state()
                return 200, {
                    "status": "ok",
                    "package": "servo_ratio_rank",
                    "active_policy": state["active_policy"]["policy_version"],
                    "revision": state["revision"],
                }
            if verb == "GET" and path == "/routes":
                return 200, {"routes": list(SUPPORTED_ROUTES)}
            if verb == "GET" and path == "/api/v1/gear/state":
                return 200, self.coordinator.get_state()
            if verb == "GET" and path == "/api/v1/gear/audit":
                return 200, self.coordinator.get_audit()
            if verb == "POST" and path == "/api/v1/gear/batches":
                payload = self._decode_json(body)
                return 200, self.coordinator.process_batch(payload)
            if verb == "POST" and path == "/api/v1/gear/policies/rollback":
                payload = self._decode_json(body)
                return 200, self.coordinator.rollback_policy(payload)
            if verb == "POST" and path == "/api/v1/gear/rank":
                payload = self._decode_json(body)
                return 200, self.coordinator.rank_pairs(payload)

            # ---- Fragment assembly sessions ---------------------------------
            if verb == "POST" and path == "/api/v1/gear/fragment-sessions":
                payload = self._decode_json(body)
                return 200, self.coordinator.create_fragment_session(payload)
            if verb == "GET" and path == "/api/v1/gear/fragment-sessions":
                return 200, self.coordinator.list_fragment_sessions()

            match = _FRAGMENT_UPLOAD_RE.match(path)
            if verb == "POST" and match:
                payload = self._decode_json(body)
                return 200, self.coordinator.upload_fragment(payload, session_id=match.group(1))

            match = _FRAGMENT_REFRESH_RE.match(path)
            if verb == "POST" and match:
                payload = self._decode_json(body)
                payload.setdefault("session_id", match.group(1))
                return 200, self.coordinator.refresh_fragment_session(payload)

            match = _FRAGMENT_SESSION_RE.match(path)
            if verb == "GET" and match:
                return 200, self.coordinator.get_fragment_session(match.group(1))

            match = _FRAGMENT_COMMIT_RE.match(path)
            if verb == "POST" and match:
                payload = self._decode_json(body)
                payload.setdefault("session_id", match.group(1))
                payload["mode"] = "commit"
                return 200, self.coordinator.refresh_fragment_session(payload)

            # ---- Alternative session route vocabulary --------------------
            if verb == "POST" and path in ("/api/v1/gear/fragments", "/api/v1/gear/sessions"):
                payload = self._decode_json(body)
                return 200, self.coordinator.create_fragment_session(payload)
            if verb == "GET" and path == "/api/v1/gear/sessions":
                return 200, self.coordinator.list_fragment_sessions()

            match = _SESSION_UPLOAD_RE.match(path)
            if verb == "POST" and match:
                payload = self._decode_json(body)
                return 200, self.coordinator.upload_fragment(payload, session_id=match.group(1))

            match = _SESSION_REFRESH_RE.match(path)
            if verb == "POST" and match:
                payload = self._decode_json(body)
                payload.setdefault("session_id", match.group(1))
                return 200, self.coordinator.refresh_fragment_session(payload)

            match = _SESSION_RE.match(path)
            if verb == "GET" and match:
                return 200, self.coordinator.get_fragment_session(match.group(1))

            # ---- Batch-scoped fragment vocabulary ------------------------
            match = _BATCH_FRAGMENT_UPLOAD_RE.match(path)
            if verb == "POST" and match:
                payload = self._decode_json(body)
                return 200, self.coordinator.upload_fragment(payload, session_id=match.group(1))

            match = _BATCH_FRAGMENT_REFRESH_RE.match(path)
            if verb == "POST" and match:
                payload = self._decode_json(body)
                payload.setdefault("session_id", match.group(1))
                return 200, self.coordinator.refresh_fragment_session(payload)

            return 404, {"error": "not_found", "method": verb, "path": path}
        except FragmentSessionNotFoundError as exc:
            return 404, {"error": "session_not_found", "detail": str(exc)}
        except (OptimisticLockError, IdempotencyConflictError, StalePolicyError) as exc:
            return 409, {"error": "conflict", "detail": str(exc)}
        except PolicyLedgerError as exc:
            return 400, {"error": "ledger_error", "detail": str(exc)}
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            return 400, {"error": "bad_request", "detail": str(exc)}

    @staticmethod
    def _decode_json(body: bytes | None) -> dict[str, Any]:
        if not body:
            return {}
        parsed = json.loads(body.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON request body must be an object")
        return parsed


def create_server(host: str, port: int, coordinator: ServoRankCoordinator) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to host:port serving ServoApiRouter."""
    router = ServoApiRouter(coordinator)

    class ServoRequestHandler(BaseHTTPRequestHandler):
        def _write_json(self, status: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            status, payload = router.dispatch("GET", self.path)
            self._write_json(status, payload)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            status, payload = router.dispatch("POST", self.path, raw)
            self._write_json(status, payload)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), ServoRequestHandler)
