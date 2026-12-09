"""Tests for fragmented paired-selection reassembly and system-driven refresh."""

from contextlib import redirect_stdout
from dataclasses import asdict
import io
import json
import unittest

from servo_ratio_rank.cli import main as cli_main
from servo_ratio_rank.coordinator import ServoRankCoordinator
from servo_ratio_rank.gear_fragment_session.contracts import (
    ACTION_COMMIT,
    ACTION_PREVIEW,
    ACTION_WAIT,
    FragmentAssemblyConfig,
    FragmentSessionInvalidatedError,
    FragmentSessionNotFoundError,
    FragmentSlotConflictError,
    SESSION_COMMITTED,
    SESSION_INVALIDATED,
)
from servo_ratio_rank.gear_fragment_session.replay import (
    run_fragment_assembly_replay,
    run_fragment_bench,
)
from servo_ratio_rank.gear_fragment_session.service import (
    FragmentSessionStore,
    ranking_from_normalized,
)
from servo_ratio_rank.gear_parity_probe.service import generate_synthetic_gear_pairs
from servo_ratio_rank.gear_query_batch.contracts import GearCandidatePair
from servo_ratio_rank.http_api import ServoApiRouter
from servo_ratio_rank.reducer_ckpt_wal.contracts import IdempotencyConflictError, StalePolicyError

BASE_TS = 1_733_700_000_000
WINDOW = {
    "window_start_ms": BASE_TS - 1_000,
    "window_end_ms": BASE_TS + 120 * 20 + 10_000,
    "late_grace_ms": 2_500,
    "batch_size": 13,
    "pad_to_batch": True,
}


def build_records(seed: int = 5, items: int = 80):
    """Synthetic records plus one future and one expired out-of-window sample."""
    pairs = generate_synthetic_gear_pairs(items, seed=seed, include_padding=True, include_sentinels=True)
    future = generate_synthetic_gear_pairs(1, seed=seed + 100)[0]
    future = GearCandidatePair(
        **{**future.__dict__, "pair_id": "P-FUTURE-0", "timestamp_ms": BASE_TS + 10_000_000}
    )
    expired = generate_synthetic_gear_pairs(1, seed=seed + 101)[0]
    expired = GearCandidatePair(
        **{**expired.__dict__, "pair_id": "P-EXPIRED-0", "timestamp_ms": BASE_TS - 10_000_000}
    )
    records = [asdict(p) for p in pairs + [future, expired]]
    return records


def split_with_empty_slot(records, slot_count: int = 6, empty_index: int = 3):
    """Split records into contiguous chunks mapped to canonical slot indices,
    leaving ``empty_index`` as an explicitly empty slot."""
    occupied = [i for i in range(slot_count) if i != empty_index]
    size = (len(records) + len(occupied) - 1) // len(occupied)
    chunks = [records[i : i + size] for i in range(0, len(records), size)]
    assert len(chunks) == len(occupied), (len(chunks), len(occupied))
    payloads = {slot: chunk for slot, chunk in zip(occupied, chunks)}
    payloads[empty_index] = []
    arrival = [slot for slot in range(slot_count)]
    arrival.reverse()
    # A fixed shuffled order (empty slot arrives in the middle-ish).
    arrival = [5, 0, 4, 1, empty_index, 2, 3][: slot_count] if slot_count == 6 else arrival
    return payloads, arrival


class TestFragmentParity(unittest.TestCase):
    def setUp(self) -> None:
        self.records = build_records()
        self.payloads, self.arrival = split_with_empty_slot(self.records)

    def tearDown(self) -> None:
        pass

    def test_shuffled_fragments_empty_slot_window_match_full_batch(self) -> None:
        ref = ServoRankCoordinator(":memory:")
        frag = ServoRankCoordinator(":memory:")
        try:
            full = ref.process_batch(
                {"batch_id": "FULL-REF", "policy_version": "v1.0-baseline", **WINDOW, "pairs": self.records}
            )
            created = frag.create_fragment_session(
                {
                    "session_id": "PARITY-S1",
                    "policy_version": "v1.0-baseline",
                    "total_fragments": 6,
                    "auto_commit": True,
                    **WINDOW,
                }
            )
            self.assertIn(created["status"], ("OPEN", "COLLECTING"))

            last_resp = None
            for idx in self.arrival:
                last_resp = frag.upload_fragment(
                    {"session_id": "PARITY-S1", "fragment_index": idx, "pairs": self.payloads[idx]}
                )
            self.assertEqual(last_resp["mode"], "committed")
            self.assertTrue(last_resp["ack"]["complete"])

            view = frag.get_fragment_session("PARITY-S1")
            self.assertEqual(view["status"], SESSION_COMMITTED)
            self.assertEqual(list(view["missing_slots"]), [])
            self.assertIn(3, view["empty_slots"])

            assembled = view["commit"]
            max_w_diff = max(
                abs(a - b) for a, b in zip(assembled["weights"], full["weights"])
            )
            self.assertLessEqual(max_w_diff, 1e-11)
            self.assertEqual(
                assembled["ingestion"]["total_received"], len(self.records)
            )
            self.assertEqual(assembled["ingestion"]["rejected_future"], 1)
            self.assertEqual(assembled["ingestion"]["rejected_expired"], 1)
            self.assertEqual(
                assembled["ingestion"]["rejected_future"], full["ingestion"]["rejected_future"]
            )
            self.assertEqual(
                assembled["ingestion"]["rejected_expired"], full["ingestion"]["rejected_expired"]
            )

            # Ranking order must match a whole-batch ranking built from the same
            # committed weights and normalization artifacts.
            _resp, artifacts = ref._execute_batch(
                {"batch_id": "FULL-REF-ART", "policy_version": "v1.0-baseline", **WINDOW, "pairs": self.records}
            )
            ref_ranking = ranking_from_normalized(artifacts.norm_full, full["weights"])
            frag_ids = [row["pair_id"] for row in view["ranking"]]
            ref_ids = [entry.pair_id for entry in ref_ranking]
            self.assertEqual(frag_ids, ref_ids)
            self.assertEqual([row["rank"] for row in view["ranking"]], list(range(1, len(frag_ids) + 1)))
            # Scores are deterministic and finite.
            for row in view["ranking"]:
                self.assertIsInstance(row["score"], float)
                self.assertTrue(-1.0 <= row["preference_prob"] <= 1.0)
        finally:
            ref.close()
            frag.close()

    def test_open_ended_session_explicit_commit_matches_batch(self) -> None:
        """Sessions without a declared plan finalize via explicit refresh."""
        records = [asdict(p) for p in generate_synthetic_gear_pairs(30, seed=9)]
        coord = ServoRankCoordinator(":memory:")
        ref = ServoRankCoordinator(":memory:")
        try:
            full = ref.process_batch({"batch_id": "OPEN-FULL", "pairs": records, "batch_size": 7})
            coord.create_fragment_session({"session_id": "OPEN-S", "batch_size": 7, "auto_commit": False})
            half = len(records) // 2
            coord.upload_fragment({"session_id": "OPEN-S", "fragment_index": 0, "pairs": records[:half]})
            coord.upload_fragment({"session_id": "OPEN-S", "fragment_index": 1, "pairs": records[half:]})
            status = coord.get_fragment_session("OPEN-S")
            self.assertEqual(status["status"], "COLLECTING")
            committed = coord.refresh_fragment_session({"session_id": "OPEN-S", "mode": "commit"})
            self.assertEqual(committed["mode"], "committed")
            max_diff = max(
                abs(a - b) for a, b in zip(committed["commit"]["weights"], full["weights"])
            )
            self.assertLessEqual(max_diff, 1e-11)
        finally:
            coord.close()
            ref.close()


class TestFragmentIdempotency(unittest.TestCase):
    def test_resend_fragment_counts_once_and_result_stable(self) -> None:
        records = [asdict(p) for p in generate_synthetic_gear_pairs(40, seed=12, include_padding=True)]
        chunks = [records[i : i + 10] for i in range(0, len(records), 10)]
        coord = ServoRankCoordinator(":memory:")
        try:
            coord.create_fragment_session(
                {"session_id": "IDEM-S", "total_fragments": len(chunks), "batch_size": 8,
                 "window_start_ms": BASE_TS - 10_000, "window_end_ms": BASE_TS + 1_000_000,
                 "late_grace_ms": 5000}
            )
            bodies = [
                {"session_id": "IDEM-S", "fragment_index": i, "pairs": chunk}
                for i, chunk in enumerate(chunks)
            ]
            for body in bodies:
                resp = coord.upload_fragment(body)
            view1 = coord.get_fragment_session("IDEM-S")
            self.assertEqual(view1["status"], SESSION_COMMITTED)
            revision1 = coord.get_state()["revision"]
            weights1 = list(view1["weights"])
            ranking1 = [row["pair_id"] for row in view1["ranking"]]
            receipt_rev1 = view1["commit_receipt"]["revision"]

            # Resend every fragment twice more (same bytes/objects).
            last_resend = None
            for _ in range(2):
                for body in bodies:
                    resp = coord.upload_fragment(body)
                    self.assertTrue(resp["ack"]["deduplicated"])
                    self.assertEqual(resp["mode"], "committed")
                    last_resend = resp
            # Post-commit resend responses still report the full assembly stats
            # even though fragment payloads were released after commit.
            self.assertEqual(last_resend["assembly"]["assembled_pairs"], 40)
            self.assertEqual(last_resend["assembly"]["duplicate_pairs_skipped"], 0)

            # Explicit refresh is idempotent and returns the same receipt.
            again = coord.refresh_fragment_session({"session_id": "IDEM-S"})
            self.assertEqual(again["commit"]["receipt"]["revision"], receipt_rev1)

            view2 = coord.get_fragment_session("IDEM-S")
            self.assertEqual(coord.get_state()["revision"], revision1)
            self.assertEqual(view2["weights"], weights1)
            self.assertEqual([r["pair_id"] for r in view2["ranking"]], ranking1)
        finally:
            coord.close()

    def test_conflicting_resend_is_conflict(self) -> None:
        records = [asdict(p) for p in generate_synthetic_gear_pairs(12, seed=13)]
        coord = ServoRankCoordinator(":memory:")
        try:
            coord.create_fragment_session({"session_id": "CONF-S", "total_fragments": 2})
            coord.upload_fragment({"session_id": "CONF-S", "fragment_index": 0, "fragment_id": "F0",
                                   "pairs": records[:6]})
            with self.assertRaises(IdempotencyConflictError):
                coord.upload_fragment({"session_id": "CONF-S", "fragment_index": 0, "fragment_id": "F0",
                                       "pairs": records[6:]})
            # Same slot index reused with different content (no fragment id).
            with self.assertRaises(FragmentSlotConflictError):
                coord.upload_fragment({"session_id": "CONF-S", "fragment_index": 1,
                                       "pairs": records[:4]})
                coord.upload_fragment({"session_id": "CONF-S", "fragment_index": 1,
                                       "pairs": records[4:8]})
        finally:
            coord.close()

    def test_unknown_session_raises_not_found(self) -> None:
        coord = ServoRankCoordinator(":memory:")
        try:
            with self.assertRaises(FragmentSessionNotFoundError):
                coord.get_fragment_session("NOPE")
            with self.assertRaises(FragmentSessionNotFoundError):
                coord.upload_fragment({"session_id": "NOPE", "fragment_index": 0, "pairs": []})
        finally:
            coord.close()


class TestSystemRefreshDecision(unittest.TestCase):
    def test_system_gates_wait_preview_commit_and_preview_is_read_only(self) -> None:
        records = [asdict(p) for p in generate_synthetic_gear_pairs(40, seed=14)]
        coord = ServoRankCoordinator(":memory:")
        try:
            coord.create_fragment_session(
                {"session_id": "GATE-S", "total_fragments": 4, "min_preview_coverage": 0.5,
                 "min_preview_pairs": 8, "auto_commit": True}
            )
            # 1/4 slots, 2 pairs -> WAIT.
            r0 = coord.upload_fragment({"session_id": "GATE-S", "fragment_index": 0, "pairs": records[:2]})
            self.assertEqual(r0["refresh"]["action"], ACTION_WAIT)
            waiting = coord.refresh_fragment_session({"session_id": "GATE-S"})
            self.assertEqual(waiting["mode"], "waiting")
            self.assertEqual(coord.get_state()["revision"], 1)
            ckpt = coord.ledger.get_latest_checkpoint("v1.0-baseline")
            self.assertEqual(ckpt.step, 0)
            self.assertEqual(ckpt.weights, (0.0,) * 6)

            # 2/4 slots and 14 pairs -> PREVIEW, no ledger advancement.
            r1 = coord.upload_fragment({"session_id": "GATE-S", "fragment_index": 1, "pairs": records[2:14]})
            self.assertEqual(r1["refresh"]["action"], ACTION_PREVIEW)
            preview = coord.refresh_fragment_session({"session_id": "GATE-S"})
            self.assertEqual(preview["mode"], "preview")
            self.assertTrue(preview["preview"]["provisional"])
            self.assertEqual(preview["preview"]["weights"], [0.0] * 6)
            self.assertGreater(len(preview["preview"]["ranking"]), 0)
            self.assertEqual(coord.get_state()["revision"], 1)

            # Remaining slots -> system commits the canonical full set once.
            coord.upload_fragment({"session_id": "GATE-S", "fragment_index": 2, "pairs": records[14:28]})
            last = coord.upload_fragment({"session_id": "GATE-S", "fragment_index": 3, "pairs": records[28:]})
            self.assertEqual(last["mode"], "committed")
            self.assertEqual(last["refresh"]["action"], ACTION_COMMIT)
            state = coord.get_state()
            self.assertGreaterEqual(state["revision"], 2)
            view = coord.get_fragment_session("GATE-S")
            self.assertEqual(view["status"], SESSION_COMMITTED)
            self.assertNotEqual(view["weights"], [0.0] * 6)
        finally:
            coord.close()

    def test_store_assembly_order_dedup_and_empty_slots(self) -> None:
        store = FragmentSessionStore()
        cfg = FragmentAssemblyConfig(total_fragments=3, dedup_pair_keys=True)
        session = store.create_session(
            session_id="STORE-S", policy_version="v1.0-baseline", created_revision=1, config=cfg
        )
        pairs = generate_synthetic_gear_pairs(9, seed=15)
        # Out-of-order slots; slot 2 is empty; pair GP-00000 is duplicated in slot 0.
        store.add_fragment("STORE-S", fragment_index=1, raw_pairs=pairs[3:9])
        store.add_fragment("STORE-S", fragment_index=2, raw_pairs=[])
        store.add_fragment("STORE-S", fragment_index=0, raw_pairs=list(pairs[:3]) + [pairs[0]])
        assembly = store.assemble(session)
        self.assertEqual(assembly.slot_order, (0, 1, 2))
        self.assertEqual(assembly.empty_slots, (2,))
        self.assertEqual(assembly.missing_slots, ())
        self.assertEqual(assembly.duplicate_pairs_skipped, 1)
        # Canonical slot order reconstructs the original sequence minus the dup.
        ids = [p.pair_id for p in assembly.pairs]
        self.assertEqual(ids, [f"GP-{i:05d}" for i in range(9)])
        decision = store.decide(session)
        self.assertEqual(decision.action, ACTION_COMMIT)


class TestRollbackInvalidation(unittest.TestCase):
    def test_rollback_immediately_invalidates_open_sessions_via_coordinator_and_http(self) -> None:
        records = [asdict(p) for p in generate_synthetic_gear_pairs(24, seed=16)]
        coord = ServoRankCoordinator(":memory:")
        router = ServoApiRouter(coord)
        try:
            coord.ledger.activate_policy("v2.0-experimental", expected_revision=1)
            rev = coord.get_state()["revision"]
            coord.create_fragment_session(
                {"session_id": "RB-S", "policy_version": "v2.0-experimental", "total_fragments": 3}
            )
            coord.upload_fragment(
                {"session_id": "RB-S", "policy_version": "v2.0-experimental",
                 "fragment_index": 0, "pairs": records[:8]}
            )
            coord.upload_fragment(
                {"session_id": "RB-S", "policy_version": "v2.0-experimental",
                 "fragment_index": 1, "pairs": records[8:16]}
            )
            view = coord.get_fragment_session("RB-S")
            self.assertEqual(view["status"], "COLLECTING")

            rb = coord.rollback_policy(
                {"target_version": "v1.0-baseline", "expected_revision": rev, "reason": "test-rollback"}
            )
            self.assertEqual(rb["fragment_sessions_invalidated"], 1)

            dead = coord.get_fragment_session("RB-S")
            self.assertEqual(dead["status"], SESSION_INVALIDATED)
            self.assertTrue(dead["invalidated_reason"])

            with self.assertRaises(FragmentSessionInvalidatedError):
                coord.upload_fragment({"session_id": "RB-S", "fragment_index": 2, "pairs": records[16:]})
            with self.assertRaises(StalePolicyError):
                coord.refresh_fragment_session({"session_id": "RB-S"})

            body = json.dumps({"fragment_index": 2, "pairs": records[16:]}).encode()
            status, payload = router.dispatch(
                "POST", "/api/v1/gear/fragment-sessions/RB-S/fragments", body
            )
            self.assertEqual(status, 409)
            self.assertEqual(payload["error"], "conflict")

            status, got = router.dispatch("GET", "/api/v1/gear/fragment-sessions/RB-S")
            self.assertEqual(status, 200)
            self.assertEqual(got["status"], SESSION_INVALIDATED)
        finally:
            coord.close()

    def test_committed_session_remains_historical_after_same_policy_rollback(self) -> None:
        records = [asdict(p) for p in generate_synthetic_gear_pairs(16, seed=17)]
        coord = ServoRankCoordinator(":memory:")
        try:
            coord.create_fragment_session({"session_id": "DONE-S", "total_fragments": 2, "batch_size": 6})
            coord.upload_fragment({"session_id": "DONE-S", "fragment_index": 0, "pairs": records[:8]})
            coord.upload_fragment({"session_id": "DONE-S", "fragment_index": 1, "pairs": records[8:]})
            rev = coord.get_state()["revision"]
            rb = coord.rollback_policy({"target_version": "v1.0-baseline", "expected_revision": rev})
            self.assertEqual(rb["fragment_sessions_invalidated"], 0)
            view = coord.get_fragment_session("DONE-S")
            self.assertEqual(view["status"], SESSION_COMMITTED)
            self.assertIsNotNone(view["commit"])
            self.assertEqual(view["commit_receipt"]["status"], "COMMITTED")
        finally:
            coord.close()


class TestFragmentHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = ServoRankCoordinator(":memory:")
        self.router = ServoApiRouter(self.coord)

    def tearDown(self) -> None:
        self.coord.close()

    def _post(self, path: str, payload: dict) -> tuple[int, dict]:
        return self.router.dispatch("POST", path, json.dumps(payload).encode("utf-8"))

    def test_full_http_fragment_lifecycle_and_aliases(self) -> None:
        records = [asdict(p) for p in generate_synthetic_gear_pairs(20, seed=18)]
        st, created = self._post(
            "/api/v1/gear/fragment-sessions",
            {"session_id": "HTTP-FS", "total_fragments": 2, "batch_size": 5},
        )
        self.assertEqual(st, 200)
        self.assertEqual(created["session_id"], "HTTP-FS")

        st, ack1 = self._post(
            "/api/v1/gear/fragment-sessions/HTTP-FS/fragments",
            {"fragment_index": 0, "pairs": records[:10]},
        )
        self.assertEqual(st, 200)
        self.assertFalse(ack1["ack"]["deduplicated"])

        st, ack2 = self._post(
            "/api/v1/gear/fragment-sessions/HTTP-FS/fragments",
            {"fragment_index": 1, "pairs": records[10:]},
        )
        self.assertEqual(st, 200)
        self.assertEqual(ack2["mode"], "committed")
        self.assertGreater(len(ack2["ranking"]), 0)

        st, state = self.router.dispatch("GET", "/api/v1/gear/fragment-sessions/HTTP-FS")
        self.assertEqual(st, 200)
        self.assertEqual(state["status"], SESSION_COMMITTED)
        self.assertEqual(len(state["ranking"]), len(records))

        # Resend over HTTP is deduplicated.
        st, retry = self._post(
            "/api/v1/gear/fragment-sessions/HTTP-FS/fragments",
            {"fragment_index": 0, "pairs": records[:10]},
        )
        self.assertEqual(st, 200)
        self.assertTrue(retry["ack"]["deduplicated"])

        # Alternative route vocabulary works.
        st, alt = self._post("/api/v1/gear/fragments", {"session_id": "ALT-FS", "total_fragments": 1})
        self.assertEqual(st, 200)
        st, up = self._post(
            "/api/v1/gear/sessions/ALT-FS/fragments",
            {"fragment_index": 0, "pairs": records[:6]},
        )
        self.assertEqual(st, 200)
        self.assertEqual(up["mode"], "committed")
        st, got = self.router.dispatch("GET", "/api/v1/gear/sessions/ALT-FS")
        self.assertEqual(st, 200)
        self.assertEqual(got["status"], SESSION_COMMITTED)

        st, missing = self.router.dispatch("GET", "/api/v1/gear/fragment-sessions/404-X")
        self.assertEqual(st, 404)
        self.assertEqual(missing["error"], "session_not_found")

        st, routes = self.router.dispatch("GET", "/routes")
        self.assertEqual(st, 200)
        self.assertIn("POST /api/v1/gear/fragment-sessions/{session_id}/refresh", routes["routes"])

    def test_bad_fragment_body_returns_400(self) -> None:
        st, err = self.router.dispatch(
            "POST", "/api/v1/gear/fragment-sessions", b"{not-json"
        )
        self.assertEqual(st, 400)
        self.assertEqual(err["error"], "bad_request")


class TestFragmentPerformanceAndReplay(unittest.TestCase):
    def test_thousand_candidate_bench_parity_throughput_and_memory(self) -> None:
        metrics = run_fragment_bench(items=900, fragment_count=10, batch_size=50, seed=21, repeats=3)
        # Numerical equivalence is strict ...
        self.assertLessEqual(metrics.parity_max_weight_diff, 1e-11)
        self.assertEqual(metrics.parity_max_order_mismatches, 0)
        # ... while the throughput/memory non-regression bounds stay generous
        # enough to be deterministic on a contended shared host.
        self.assertGreaterEqual(metrics.throughput_ratio, 0.70)
        self.assertLessEqual(metrics.memory_ratio, 2.0)
        self.assertGreater(metrics.fragment_throughput_items_per_sec, 0.0)

    def test_full_fragment_replay_report_passes(self) -> None:
        report = run_fragment_assembly_replay(seed=23, parity_items=48, bench_items=400)
        failed = [s.scenario for s in report.scenarios if not s.passed]
        self.assertTrue(report.all_passed, f"failed scenarios: {failed}")

    def test_cli_fragment_replay_command(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(
                ["fragment-replay", "--seed", "23", "--parity-items", "36", "--bench-items", "300"]
            )
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["all_passed"])


class TestFragmentConcurrency(unittest.TestCase):
    def test_concurrent_fragment_uploads_commit_exactly_once(self) -> None:
        import threading

        records = [asdict(p) for p in generate_synthetic_gear_pairs(160, seed=77, include_padding=True)]
        k = 8
        size = (len(records) + k - 1) // k
        chunks = [records[i : i + size] for i in range(0, len(records), size)]
        self.assertEqual(len(chunks), k)

        coord = ServoRankCoordinator(":memory:")
        ref = ServoRankCoordinator(":memory:")
        try:
            full = ref.process_batch({"batch_id": "CONC-FULL", "batch_size": 13, "pairs": records})
            coord.create_fragment_session(
                {"session_id": "CONC-S", "total_fragments": k, "batch_size": 13}
            )
            errors: list[tuple[int, str]] = []
            barrier = threading.Barrier(k)

            def worker(i: int) -> None:
                try:
                    barrier.wait(timeout=10)
                    coord.upload_fragment(
                        {"session_id": "CONC-S", "fragment_index": i, "pairs": chunks[i]}
                    )
                except Exception as exc:  # noqa: BLE001
                    errors.append((i, f"{type(exc).__name__}: {exc}"))

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(k)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=30)
                self.assertFalse(thread.is_alive())

            self.assertEqual(errors, [])
            view = coord.get_fragment_session("CONC-S")
            self.assertEqual(view["status"], SESSION_COMMITTED)
            self.assertEqual(view["received_slots"], k)
            # Exactly one ledger revision advance / one batch row.
            self.assertEqual(coord.get_state()["revision"], 2)
            audit = coord.get_audit()
            rows = [b for b in audit["batches"] if b["batch_id"] == "CONC-S"]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["status"], "COMMITTED")
            max_diff = max(abs(a - b) for a, b in zip(view["weights"], full["weights"]))
            self.assertLessEqual(max_diff, 1e-11)
        finally:
            coord.close()
            ref.close()


if __name__ == "__main__":
    unittest.main()
