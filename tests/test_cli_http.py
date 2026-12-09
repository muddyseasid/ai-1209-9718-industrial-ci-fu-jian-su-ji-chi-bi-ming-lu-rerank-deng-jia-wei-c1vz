from contextlib import redirect_stdout
from dataclasses import asdict
import io
import json
import threading
import unittest
import urllib.request

from servo_ratio_rank.cli import main as cli_main
from servo_ratio_rank.coordinator import ServoRankCoordinator
from servo_ratio_rank.gear_parity_probe.service import generate_synthetic_gear_pairs
from servo_ratio_rank.http_api import ServoApiRouter, create_server


class TestCliAndHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = ServoRankCoordinator(":memory:")
        self.router = ServoApiRouter(self.coord)

    def tearDown(self) -> None:
        self.coord.close()

    def test_http_healthz_routes_state_and_404(self) -> None:
        status, health = self.router.dispatch("GET", "/healthz")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")

        status, routes = self.router.dispatch("GET", "/routes")
        self.assertEqual(status, 200)
        self.assertIn("POST /api/v1/gear/batches", routes["routes"])

        status, state = self.router.dispatch("GET", "/api/v1/gear/state")
        self.assertEqual(status, 200)
        self.assertEqual(state["active_policy"]["policy_version"], "v1.0-baseline")

        status, missing = self.router.dispatch("GET", "/api/v1/gear/unknown")
        self.assertEqual(status, 404)
        self.assertEqual(missing["error"], "not_found")

    def test_http_batch_commit_idempotency_and_conflict(self) -> None:
        pairs = [asdict(p) for p in generate_synthetic_gear_pairs(16, seed=4, include_padding=True)]
        payload = {
            "batch_id": "HTTP-GEAR-1",
            "policy_version": "v1.0-baseline",
            "expected_revision": 1,
            "batch_size": 5,
            "pairs": pairs,
        }
        raw = json.dumps(payload).encode("utf-8")
        st1, body1 = self.router.dispatch("POST", "/api/v1/gear/batches", raw)
        self.assertEqual(st1, 200)
        self.assertFalse(body1["receipt"]["deduplicated"])
        self.assertEqual(body1["receipt"]["revision"], 2)

        st2, body2 = self.router.dispatch("POST", "/api/v1/gear/batches", raw)
        self.assertEqual(st2, 200)
        self.assertTrue(body2["receipt"]["deduplicated"])

        stale_raw = json.dumps({**payload, "batch_id": "HTTP-GEAR-2", "expected_revision": 1}).encode("utf-8")
        st3, err = self.router.dispatch("POST", "/api/v1/gear/batches", stale_raw)
        self.assertEqual(st3, 409)
        self.assertEqual(err["error"], "conflict")

    def test_http_rollback_and_audit_endpoint(self) -> None:
        self.coord.ledger.activate_policy("v2.0-high-torque", expected_revision=1)
        pairs = [asdict(p) for p in generate_synthetic_gear_pairs(12, seed=6, policy_version="v2.0-high-torque")]
        b_raw = json.dumps(
            {
                "batch_id": "HTTP-V2",
                "policy_version": "v2.0-high-torque",
                "expected_revision": 2,
                "pairs": pairs,
            }
        ).encode("utf-8")
        st_b, _ = self.router.dispatch("POST", "/api/v1/gear/batches", b_raw)
        self.assertEqual(st_b, 200)

        rb_raw = json.dumps({"target_version": "v1.0-baseline", "expected_revision": 3}).encode("utf-8")
        st_rb, rb_res = self.router.dispatch("POST", "/api/v1/gear/policies/rollback", rb_raw)
        self.assertEqual(st_rb, 200)
        self.assertEqual(rb_res["rollback"]["frozen_batches"], 1)

        st_aud, aud = self.router.dispatch("GET", "/api/v1/gear/audit")
        self.assertEqual(st_aud, 200)
        self.assertTrue(any(row["status"] == "FROZEN" for row in aud["batches"]))

    def test_http_bad_json_returns_400(self) -> None:
        st, err = self.router.dispatch("POST", "/api/v1/gear/batches", b"{bad-json")
        self.assertEqual(st, 400)
        self.assertEqual(err["error"], "bad_request")

    def test_cli_demo_bench_and_fault_replay(self) -> None:
        for args in (
            ["demo", "--items", "12", "--batch-size", "6"],
            ["bench", "--items", "90", "--batch-size", "30"],
            ["fault-replay", "--seed", "7"],
            ["fuzz", "--seed", "7"],
        ):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(args)
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertIsInstance(parsed, dict)

    def test_ephemeral_http_server_smoke(self) -> None:
        server = create_server("127.0.0.1", 0, self.coord)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["package"], "servo_ratio_rank")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
