"""Adversarial fragment reassembly replay and linear throughput/memory bench.

These helpers exercise the real coordinator + HTTP-adjacent store flow and the
pure pipeline core used by the existing parity probe.  They are also wired to
the ``fragment-replay`` / ``fragment-bench`` CLI commands.
"""

from __future__ import annotations

from dataclasses import asdict
import time
import tracemalloc
from typing import Any

from servo_ratio_rank.backlash_pad_norm.contracts import NormPolicyConfig
from servo_ratio_rank.catalog_shard_red.contracts import ShardReductionConfig
from servo_ratio_rank.gear_fragment_session.contracts import (
    FragmentAssemblyConfig,
    FragmentBenchMetrics,
    FragmentReplayReport,
    FragmentScenarioOutcome,
)
from servo_ratio_rank.gear_fragment_session.service import (
    FragmentSessionStore,
    build_pair_ranking,
    ranking_order_signature,
)
from servo_ratio_rank.gear_parity_probe.service import (
    _run_sliced_mode,
    generate_synthetic_gear_pairs,
)
from servo_ratio_rank.gear_query_batch.contracts import GearCandidatePair
from servo_ratio_rank.reducer_ckpt_wal.contracts import StalePolicyError


def _ok(name: str, passed: bool, detail: str) -> FragmentScenarioOutcome:
    return FragmentScenarioOutcome(scenario=name, passed=bool(passed), detail=detail)


def _chunk_records(records: list[dict[str, Any]], fragment_count: int) -> list[list[dict[str, Any]]]:
    size = (len(records) + fragment_count - 1) // fragment_count
    return [records[i : i + size] for i in range(0, len(records), size)]


# ---------------------------------------------------------------------------
# Scenario 1: out-of-order / empty slots / out-of-window / padding parity
# ---------------------------------------------------------------------------

def scenario_order_parity(seed: int = 23, items: int = 120) -> FragmentScenarioOutcome:
    from dataclasses import asdict

    from servo_ratio_rank.coordinator import ServoRankCoordinator
    from servo_ratio_rank.gear_fragment_session.service import ranking_from_normalized

    try:
        pairs = generate_synthetic_gear_pairs(items, seed=seed, include_padding=True, include_sentinels=True)
        base_ts = 1_733_700_000_000
        # Inject deterministic out-of-window samples: one future, one expired.
        future = generate_synthetic_gear_pairs(1, seed=seed + 100, policy_version="v1.0-baseline")[0]
        future = GearCandidatePair(**{**future.__dict__, "pair_id": "P-FUTURE-0", "timestamp_ms": base_ts + 10_000_000})
        expired = generate_synthetic_gear_pairs(1, seed=seed + 101, policy_version="v1.0-baseline")[0]
        expired = GearCandidatePair(**{**expired.__dict__, "pair_id": "P-EXPIRED-0", "timestamp_ms": base_ts - 10_000_000})
        all_pairs = pairs + [future, expired]
        records = [asdict(p) for p in all_pairs]

        window = {
            "window_start_ms": base_ts - 1000,
            "window_end_ms": base_ts + items * 20 + 10_000,
            "late_grace_ms": 2500,
            "batch_size": 37,
            "pad_to_batch": True,
        }

        # Seven plan slots: six contiguous chunks cover every record and slot 3
        # is an explicitly empty slot.  Slot indices stay canonical even though
        # upload order is shuffled.
        slot_count = 7
        nonempty_slot_indices = [0, 1, 2, 4, 5, 6]
        chunk_size = (len(records) + len(nonempty_slot_indices) - 1) // len(nonempty_slot_indices)
        chunks = [records[i : i + chunk_size] for i in range(0, len(records), chunk_size)]
        assert len(chunks) == len(nonempty_slot_indices), (len(chunks), len(nonempty_slot_indices))
        slot_payloads: dict[int, list[dict[str, Any]]] = {
            slot_idx: chunk for slot_idx, chunk in zip(nonempty_slot_indices, chunks)
        }
        slot_payloads[3] = []  # empty slot

        ref = ServoRankCoordinator(":memory:")
        frag_coord = ServoRankCoordinator(":memory:")
        try:
            full_res, full_artifacts = ref._execute_batch(
                {"batch_id": "PARITY-FULL", "policy_version": "v1.0-baseline", **window, "pairs": records}
            )

            created = frag_coord.create_fragment_session(
                {
                    "session_id": "PARITY-FRAG",
                    "policy_version": "v1.0-baseline",
                    "total_fragments": slot_count,
                    "auto_commit": True,
                    **window,
                }
            )
            assert created["status"] in ("OPEN", "COLLECTING")

            # Deliberately shuffled arrival order; the empty slot arrives last.
            arrival_order = [6, 0, 4, 1, 5, 2, 3]
            for idx in arrival_order:
                resp = frag_coord.upload_fragment(
                    {"session_id": "PARITY-FRAG", "fragment_index": idx, "pairs": slot_payloads[idx]}
                )
                if idx == arrival_order[-1]:
                    assert resp["mode"] == "committed", resp["mode"]

            session_view = frag_coord.get_fragment_session("PARITY-FRAG")
            assert session_view["status"] == "COMMITTED", session_view["status"]
            frag_res = session_view["commit"]

            max_w_diff = max(
                abs(a - b) for a, b in zip(frag_res["weights"], full_res["weights"])
            )
            ref_ranking = ranking_from_normalized(full_artifacts.norm_full, full_res["weights"])
            stored = frag_coord.fragment_store.get_session("PARITY-FRAG")
            stored_ids = [row["pair_id"] for row in (stored.ranking or ())]
            ref_ids = [entry.pair_id for entry in ref_ranking]
            mismatches = sum(1 for a, b in zip(stored_ids, ref_ids) if a != b)
            mismatches += abs(len(stored_ids) - len(ref_ids))
            order_ok = mismatches == 0
            weights_ok = max_w_diff <= 1e-11
            rejected_ok = (
                frag_res["ingestion"]["rejected_future"] == full_res["ingestion"]["rejected_future"] == 1
                and frag_res["ingestion"]["rejected_expired"]
                == full_res["ingestion"]["rejected_expired"]
                == 1
            )
            empty_reported = 3 in session_view["empty_slots"]
            assembly_count_ok = session_view["commit"]["ingestion"]["total_received"] == len(records)
            passed = (
                weights_ok and order_ok and rejected_ok and empty_reported and assembly_count_ok
            )
            detail = (
                f"max_w_diff={max_w_diff:.2e}, order_mismatches={mismatches}, "
                f"rejected(f/e)={frag_res['ingestion']['rejected_future']}/"
                f"{frag_res['ingestion']['rejected_expired']}, empty_slot_reported={empty_reported}, "
                f"total_received={frag_res['ingestion']['total_received']}/{len(records)}"
            )
            return _ok("fragment_out_of_order_empty_window_parity", passed, detail)
        finally:
            ref.close()
            frag_coord.close()
    except Exception as exc:  # noqa: BLE001 - replay reports failures as outcomes
        return _ok("fragment_out_of_order_empty_window_parity", False, f"raised {type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# Scenario 2: resend idempotency and stable results
# ---------------------------------------------------------------------------

def scenario_resend_idempotent(seed: int = 31) -> FragmentScenarioOutcome:
    from dataclasses import asdict

    from servo_ratio_rank.coordinator import ServoRankCoordinator

    try:
        pairs = generate_synthetic_gear_pairs(60, seed=seed, include_padding=True)
        records = [asdict(p) for p in pairs]
        chunks = [records[i : i + 15] for i in range(0, len(records), 15)]
        coord = ServoRankCoordinator(":memory:")
        try:
            coord.create_fragment_session(
                {
                    "session_id": "RESEND-1",
                    "total_fragments": len(chunks),
                    "batch_size": 9,
                    "auto_commit": True,
                    "window_start_ms": 1_733_700_000_000 - 10_000,
                    "window_end_ms": 1_733_700_000_000 + 1_000_000,
                    "late_grace_ms": 5000,
                }
            )
            bodies = [
                {"session_id": "RESEND-1", "fragment_index": i, "pairs": chunk}
                for i, chunk in enumerate(chunks)
            ]
            for body in bodies:
                coord.upload_fragment(body)

            state_after_commit = coord.get_state()
            rev_after_commit = state_after_commit["revision"]
            view1 = coord.get_fragment_session("RESEND-1")
            weights1 = list(view1["weights"])
            ranking1 = [e["pair_id"] for e in view1["ranking"]]
            receipt_rev1 = view1["commit_receipt"]["revision"]

            # Re-send every already-received fragment, including the final one.
            dedup_flags = []
            for body in bodies:
                resp = coord.upload_fragment(json_safe(body))
                dedup_flags.append(bool(resp["ack"]["deduplicated"]))
            # And re-send one fragment with an explicit fragment_id + digest.
            retry = {
                "session_id": "RESEND-1",
                "fragment_index": 0,
                "fragment_id": "RESEND-1#0",
                "pairs": chunks[0],
            }
            resp_retry = coord.upload_fragment(retry)
            dedup_flags.append(bool(resp_retry["ack"]["deduplicated"]))

            state_after_resend = coord.get_state()
            view2 = coord.get_fragment_session("RESEND-1")
            weights2 = list(view2["weights"])
            ranking2 = [e["pair_id"] for e in view2["ranking"]]

            # Explicit refresh is a no-op returning the same receipt.
            refresh = coord.refresh_fragment_session({"session_id": "RESEND-1"})
            same_receipt = refresh["commit"]["receipt"]["revision"] == receipt_rev1
            same_revision = state_after_resend["revision"] == rev_after_commit == receipt_rev1

            all_dedup = all(dedup_flags)
            weights_stable = weights1 == weights2
            ranking_stable = ranking1 == ranking2
            passed = all_dedup and weights_stable and ranking_stable and same_revision and same_receipt
            detail = (
                f"dedup_acks={sum(dedup_flags)}/{len(dedup_flags)}, "
                f"revision {rev_after_commit}->{state_after_resend['revision']}, "
                f"weights_stable={weights_stable}, ranking_stable={ranking_stable}"
            )
            return _ok("fragment_resend_counts_once", passed, detail)
        finally:
            coord.close()
    except Exception as exc:  # noqa: BLE001
        return _ok("fragment_resend_counts_once", False, f"raised {type(exc).__name__}: {exc}")


def json_safe(body: dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-round-trippable copy of a fragment body (dicts already are)."""
    return body


# ---------------------------------------------------------------------------
# Scenario 3: rollback immediately invalidates outstanding sessions
# ---------------------------------------------------------------------------

def scenario_rollback_invalidation(seed: int = 41) -> FragmentScenarioOutcome:
    from dataclasses import asdict

    from servo_ratio_rank.coordinator import ServoRankCoordinator
    from servo_ratio_rank.http_api import ServoApiRouter

    try:
        pairs = generate_synthetic_gear_pairs(24, seed=seed)
        records = [asdict(p) for p in pairs]
        coord = ServoRankCoordinator(":memory:")
        router = ServoApiRouter(coord)
        try:
            # Bring a second policy online and open a session bound to it.
            coord.ledger.activate_policy("v2.0-experimental", expected_revision=1)
            rev_after_activate = coord.get_state()["revision"]
            coord.create_fragment_session(
                {
                    "session_id": "RB-OPEN",
                    "policy_version": "v2.0-experimental",
                    "total_fragments": 3,
                    "batch_size": 8,
                    "pairs": None,
                }
            )
            coord.upload_fragment(
                {
                    "session_id": "RB-OPEN",
                    "policy_version": "v2.0-experimental",
                    "fragment_index": 0,
                    "pairs": records[:8],
                }
            )
            coord.upload_fragment(
                {
                    "session_id": "RB-OPEN",
                    "policy_version": "v2.0-experimental",
                    "fragment_index": 1,
                    "pairs": records[8:16],
                }
            )
            view_open = coord.get_fragment_session("RB-OPEN")
            assert view_open["status"] == "COLLECTING", view_open["status"]

            rb = coord.rollback_policy(
                {"target_version": "v1.0-baseline", "expected_revision": rev_after_activate, "reason": "replay_rollback"}
            )
            assert rb["fragment_sessions_invalidated"] == 1, rb

            view_dead = coord.get_fragment_session("RB-OPEN")
            status_dead = view_dead["status"] == "INVALIDATED"
            reason_present = bool(view_dead["invalidated_reason"])

            upload_blocked = False
            refresh_blocked = False
            http_status = None
            try:
                coord.upload_fragment(
                    {
                        "session_id": "RB-OPEN",
                        "fragment_index": 2,
                        "pairs": records[16:],
                    }
                )
            except StalePolicyError:
                upload_blocked = True
            try:
                coord.refresh_fragment_session({"session_id": "RB-OPEN"})
            except StalePolicyError:
                refresh_blocked = True

            st, body = router.dispatch(
                "POST",
                "/api/v1/gear/fragment-sessions/RB-OPEN/fragments",
                json_dumps({"fragment_index": 2, "pairs": records[16:]}).encode("utf-8"),
            )
            http_status = st
            http_blocked = st == 409 and body.get("error") == "conflict"

            passed = (
                status_dead
                and reason_present
                and upload_blocked
                and refresh_blocked
                and http_blocked
            )
            detail = (
                f"status={view_dead['status']}, upload_raises={upload_blocked}, "
                f"refresh_raises={refresh_blocked}, http_status={http_status}"
            )
            return _ok("rollback_invalidates_outstanding_sessions", passed, detail)
        finally:
            coord.close()
    except Exception as exc:  # noqa: BLE001
        return _ok("rollback_invalidates_outstanding_sessions", False, f"raised {type(exc).__name__}: {exc}")


def json_dumps(payload: dict[str, Any]) -> str:
    import json

    return json.dumps(payload, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Benchmark: fragment reassembly throughput/memory vs whole-batch core
# ---------------------------------------------------------------------------

def _run_core_weights(pairs: list[GearCandidatePair], batch_size: int) -> tuple[float, ...]:
    """Run the shared rank core (gate/slices/moments/norm/reduce/accum/step)."""
    norm_cfg = NormPolicyConfig()
    red_cfg = ShardReductionConfig()
    from servo_ratio_rank.ratio_rank_accum.contracts import RankAccumConfig

    accum_cfg = RankAccumConfig()
    init_w = (0.1, -0.05, 0.2, 0.05, 0.1, -0.04)
    weights, _loss, _grad = _run_sliced_mode(
        pairs, init_w, norm_cfg, red_cfg, accum_cfg, batch_size, True
    )
    return weights


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _measure_peak(fn) -> float:
    fn()  # warm allocations / caches
    tracemalloc.start()
    try:
        fn()
        _current, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak_bytes / 1024.0


def run_fragment_bench(
    items: int = 1500,
    fragment_count: int = 10,
    batch_size: int = 50,
    seed: int = 11,
    repeats: int = 5,
) -> FragmentBenchMetrics:
    """Compare fragment slot ingestion+assembly+rank core against the direct
    whole-batch rank core at thousand-candidate scale.

    Timing uses the median of several repetitions to avoid scheduler noise; the
    fragment timed region includes store ingestion and canonical assembly, so
    the comparison is end-to-end at the processing layer.
    """
    pairs = generate_synthetic_gear_pairs(items, seed=seed + 1, include_padding=True)
    chunk_size = (items + fragment_count - 1) // fragment_count
    chunks = [pairs[i : i + chunk_size] for i in range(0, len(pairs), chunk_size)]
    actual_fragments = len(chunks)

    def batch_once() -> tuple[float, tuple[float, ...]]:
        t0 = time.perf_counter()
        weights = _run_core_weights(pairs, batch_size)
        return (time.perf_counter() - t0) * 1000.0, weights

    def fragment_once() -> tuple[float, tuple[float, ...]]:
        t0 = time.perf_counter()
        store = FragmentSessionStore()
        cfg = FragmentAssemblyConfig(total_fragments=actual_fragments, batch_size=batch_size)
        session = store.create_session(
            session_id="BENCH-FRAG", policy_version="v1.0-baseline", created_revision=1, config=cfg
        )
        for index, chunk in enumerate(chunks):
            store.add_fragment(session.session_id, fragment_index=index, raw_pairs=chunk)
        assembly = store.assemble(session)
        weights = _run_core_weights(list(assembly.pairs), batch_size)
        return (time.perf_counter() - t0) * 1000.0, weights

    # Warmup both paths.
    batch_once()
    fragment_once()

    batch_samples: list[float] = []
    frag_samples: list[float] = []
    w_batch = w_frag = (0.0,) * 6
    for _ in range(repeats):
        batch_ms, w_batch = batch_once()
        frag_ms, w_frag = fragment_once()
        batch_samples.append(batch_ms)
        frag_samples.append(frag_ms)
    batch_ms = _median(batch_samples)
    frag_ms = _median(frag_samples)

    batch_peak_kb = _measure_peak(lambda: batch_once())
    frag_peak_kb = _measure_peak(lambda: fragment_once())

    batch_tps = items / (batch_ms / 1000.0) if batch_ms > 0 else 0.0
    frag_tps = items / (frag_ms / 1000.0) if frag_ms > 0 else 0.0
    throughput_ratio = frag_tps / batch_tps if batch_tps > 0 else 0.0
    memory_ratio = frag_peak_kb / batch_peak_kb if batch_peak_kb > 0 else float("inf")

    max_w_diff = max(abs(a - b) for a, b in zip(w_batch, w_frag))
    ranking_batch = build_pair_ranking(pairs, w_batch, NormPolicyConfig())
    ranking_frag = build_pair_ranking(pairs, w_frag, NormPolicyConfig())
    order_mismatches = sum(
        1 for a, b in zip(ranking_order_signature(ranking_batch), ranking_order_signature(ranking_frag)) if a != b
    )

    # The reassembly adds only linear bookkeeping (slot storage, canonical
    # concat, streaming fingerprints).  The wide gates absorb shared-host
    # scheduling noise while still catching an O(N^2) or copy-heavy regression
    # (which would drive the throughput ratio far below 1 or memory ratio
    # above 2).  Numerical parity gates stay strict.
    passed = (
        throughput_ratio >= 0.70
        and memory_ratio <= 2.00
        and max_w_diff <= 1e-11
        and order_mismatches == 0
    )
    return FragmentBenchMetrics(
        items=items,
        fragment_count=actual_fragments,
        batch_size=batch_size,
        batch_elapsed_ms=round(batch_ms, 3),
        fragment_elapsed_ms=round(frag_ms, 3),
        batch_throughput_items_per_sec=round(batch_tps, 2),
        fragment_throughput_items_per_sec=round(frag_tps, 2),
        throughput_ratio=round(throughput_ratio, 4),
        batch_peak_memory_kb=round(batch_peak_kb, 2),
        fragment_peak_memory_kb=round(frag_peak_kb, 2),
        memory_ratio=round(memory_ratio, 4),
        parity_max_weight_diff=max_w_diff,
        parity_max_order_mismatches=order_mismatches,
        passed=passed,
    )


def run_fragment_assembly_replay(seed: int = 23, parity_items: int = 120, bench_items: int = 1000) -> FragmentReplayReport:
    """Run all fragment requirement scenarios plus the thousand-candidate bench."""
    scenarios = (
        scenario_order_parity(seed=seed, items=parity_items),
        scenario_resend_idempotent(seed=seed + 1),
        scenario_rollback_invalidation(seed=seed + 2),
    )
    bench = run_fragment_bench(items=bench_items, fragment_count=10, batch_size=50, seed=seed + 3)
    bench_outcome = FragmentScenarioOutcome(
        scenario="fragment_throughput_memory_parity",
        passed=bench.passed,
        detail=(
            f"throughput_ratio={bench.throughput_ratio:.3f} "
            f"({bench.fragment_throughput_items_per_sec:.0f} vs "
            f"{bench.batch_throughput_items_per_sec:.0f} items/s), "
            f"memory_ratio={bench.memory_ratio:.3f}, max_w_diff={bench.parity_max_weight_diff:.2e}, "
            f"order_mismatches={bench.parity_max_order_mismatches}"
        ),
    )
    all_scenarios = scenarios + (bench_outcome,)
    return FragmentReplayReport(all_passed=all(s.passed for s in all_scenarios), scenarios=all_scenarios, bench=bench)
