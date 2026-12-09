"""Five-way parity verification, O(N) linear scaling bench, and fault replay."""

from decimal import Decimal
import math
import random
import time
import tracemalloc
from typing import Sequence

from servo_ratio_rank.backlash_pad_norm.contracts import NormPolicyConfig
from servo_ratio_rank.backlash_pad_norm.service import (
    compute_shard_moments,
    merge_channel_moments,
    normalize_gear_pairs,
)
from servo_ratio_rank.catalog_shard_red.contracts import ShardReductionConfig
from servo_ratio_rank.catalog_shard_red.service import (
    merge_shard_reductions,
    partition_by_catalog_shard,
    reduce_shard_pairwise,
)
from servo_ratio_rank.gear_parity_probe.contracts import (
    BenchMetrics,
    FaultReplayReport,
    FaultScenarioOutcome,
    FiveWayParityResult,
)
from servo_ratio_rank.gear_query_batch.contracts import (
    FEATURE_DIM,
    GearCandidatePair,
    WindowGateConfig,
)
from servo_ratio_rank.gear_query_batch.service import (
    make_padding_pair,
    slice_micro_batches,
)
from servo_ratio_rank.ratio_rank_accum.contracts import RankAccumConfig
from servo_ratio_rank.ratio_rank_accum.service import (
    accumulate_reduction,
    apply_accumulated_step,
    create_accum_state,
)
from servo_ratio_rank.reducer_ckpt_wal.contracts import StalePolicyError
from servo_ratio_rank.reducer_ckpt_wal.service import ReducerWalLedger, compute_payload_digest

CATALOG_SHARDS = ("shard-helical", "shard-spur", "shard-flange", "shard-robotic")
RATIOS = (5.0, 10.0, 16.0, 25.0, 40.0, 80.0)


def generate_synthetic_gear_pairs(
    count: int,
    seed: int = 42,
    include_padding: bool = False,
    include_sentinels: bool = False,
    policy_version: str = "v1.0-baseline",
    base_ts_ms: int = 1_733_700_000_000,
) -> list[GearCandidatePair]:
    """Generate realistic synthetic servo planetary gearbox candidate pairs."""
    rng = random.Random(seed)
    pairs: list[GearCandidatePair] = []
    for i in range(count):
        if include_padding and i % 9 == 8:
            pairs.append(
                make_padding_pair(
                    slot_index=i,
                    policy_version=policy_version,
                    timestamp_ms=base_ts_ms + i * 20,
                    catalog_shard=CATALOG_SHARDS[i % len(CATALOG_SHARDS)],
                )
            )
            continue

        ratio = RATIOS[i % len(RATIOS)]
        pos = [
            round(math.log(ratio) + rng.uniform(0.15, 0.55), 6),
            round(rng.uniform(0.5, 2.2), 6),
            round(rng.uniform(1.1, 2.8), 6),
            round(rng.uniform(0.7, 1.4), 6),
            round(rng.uniform(0.92, 0.98), 6),
            round(rng.uniform(18.0, 55.0), 6),
        ]
        neg = [
            round(pos[0] - rng.uniform(0.08, 0.45), 6),
            round(pos[1] - rng.uniform(0.1, 0.9), 6),
            round(pos[2] - rng.uniform(0.1, 1.0), 6),
            round(pos[3] - rng.uniform(0.05, 0.4), 6),
            round(pos[4] - rng.uniform(0.01, 0.05), 6),
            round(pos[5] - rng.uniform(2.0, 12.0), 6),
        ]
        if include_sentinels and i % 11 == 5:
            neg[i % FEATURE_DIM] = -9999.0

        pairs.append(
            GearCandidatePair(
                pair_id=f"GP-{i:05d}",
                query_id=f"Q-{i // 3:04d}",
                pos_sku=f"PGX-{100 + (i % 40)}",
                neg_sku=f"PLE-{200 + (i % 40)}",
                catalog_shard=CATALOG_SHARDS[i % len(CATALOG_SHARDS)],
                timestamp_ms=base_ts_ms + i * 20,
                policy_version=policy_version,
                pos_features=tuple(pos),
                neg_features=tuple(neg),
                gear_ratio=ratio,
                nominal_torque_nm=round(140.0 + ratio * 12.0 + rng.uniform(-10.0, 20.0), 3),
                nominal_backlash_arcmin=round(1.5 + (i % 4) * 1.2, 3),
                pair_weight=round(rng.uniform(0.7, 1.3), 4),
                is_padding=False,
            )
        )
    return pairs


def _run_sliced_mode(
    ordered_pairs: Sequence[GearCandidatePair],
    weights: Sequence[float],
    norm_cfg: NormPolicyConfig,
    red_cfg: ShardReductionConfig,
    accum_cfg: RankAccumConfig,
    batch_size: int,
    pad_to_batch: bool,
) -> tuple[tuple[float, ...], float, tuple[Decimal, ...]]:
    ts_vals = [p.timestamp_ms for p in ordered_pairs] or [0]
    gate_cfg = WindowGateConfig(
        window_start_ms=min(ts_vals),
        window_end_ms=max(ts_vals),
        late_grace_ms=5000,
        max_batch_size=max(512, len(ordered_pairs) + 16),
    )
    ingest = slice_micro_batches(
        ordered_pairs,
        gate_cfg,
        batch_size=batch_size,
        pad_to_batch=pad_to_batch,
        policy_version=norm_cfg.policy_version,
    )
    # Compute associative shard moments across slices so normalization matches full batch
    slice_moments = [compute_shard_moments(sl.pairs, norm_cfg) for sl in ingest.slices]
    global_moments = merge_channel_moments(slice_moments)

    state = create_accum_state(weights, policy_version=accum_cfg.policy_version, step=0)
    grad_total = [Decimal(0)] * len(weights)
    for sl in ingest.slices:
        normed, _ = normalize_gear_pairs(sl.pairs, norm_cfg, precomputed_moments=global_moments)
        red = reduce_shard_pairwise(normed, weights, red_cfg, shard_id=f"slice-{sl.slice_index}")
        grad_total = [grad_total[k] + red.grad_sum[k] for k in range(len(weights))]
        state = accumulate_reduction(state, red)

    next_state, report = apply_accumulated_step(state, accum_cfg)
    return next_state.weights, report.mean_loss, tuple(grad_total)


def verify_five_way_parity(
    pairs: Sequence[GearCandidatePair],
    weights: Sequence[float] | None = None,
    policy_version: str = "v1.0-baseline",
    seed: int = 7,
    tolerance: float = 1e-11,
) -> FiveWayParityResult:
    """Verify numerical parity across single, micro-batch, full-batch, shuffled, and sharded modes."""
    init_w = tuple(weights) if weights is not None else (0.15, -0.1, 0.25, 0.05, 0.12, -0.08)
    norm_cfg = NormPolicyConfig(policy_version=policy_version)
    red_cfg = ShardReductionConfig(policy_version=policy_version)
    accum_cfg = RankAccumConfig(policy_version=policy_version)

    n = max(1, len(pairs))
    shuffled = list(pairs)
    random.Random(seed).shuffle(shuffled)

    w_single, l_single, g_single = _run_sliced_mode(pairs, init_w, norm_cfg, red_cfg, accum_cfg, 1, False)
    w_micro, l_micro, g_micro = _run_sliced_mode(pairs, init_w, norm_cfg, red_cfg, accum_cfg, 7, True)
    w_full, l_full, g_full = _run_sliced_mode(pairs, init_w, norm_cfg, red_cfg, accum_cfg, n, False)
    w_shuf, l_shuf, g_shuf = _run_sliced_mode(shuffled, init_w, norm_cfg, red_cfg, accum_cfg, 5, True)

    # Mode 5: shard split by catalog_shard -> moment merge -> per-shard reduction -> merge
    normed_all, _ = normalize_gear_pairs(shuffled, norm_cfg)
    shard_map = partition_by_catalog_shard(normed_all)
    shard_reds = [
        reduce_shard_pairwise(items, init_w, red_cfg, shard_id=shard_name)
        for shard_name, items in shard_map.items()
    ]
    merged_red = merge_shard_reductions(shard_reds, policy_version=policy_version)
    st_shard = accumulate_reduction(create_accum_state(init_w, policy_version=policy_version), merged_red)
    next_shard, rep_shard = apply_accumulated_step(st_shard, accum_cfg)
    w_shard, l_shard, g_shard = next_shard.weights, rep_shard.mean_loss, merged_red.grad_sum

    mode_weights = {
        "single_item": w_single,
        "micro_batch": w_micro,
        "full_batch": w_full,
        "shuffled": w_shuf,
        "sharded_merge": w_shard,
    }
    mode_losses = {
        "single_item": l_single,
        "micro_batch": l_micro,
        "full_batch": l_full,
        "shuffled": l_shuf,
        "sharded_merge": l_shard,
    }
    mode_grads = [g_single, g_micro, g_full, g_shuf, g_shard]

    max_w_diff = max(
        abs(w[k] - w_full[k]) for w in mode_weights.values() for k in range(len(init_w))
    )
    max_l_diff = max(abs(l - l_full) for l in mode_losses.values())
    max_g_diff = max(
        float(abs(g[k] - g_full[k])) for g in mode_grads for k in range(len(init_w))
    )
    passed = max_w_diff <= tolerance and max_l_diff <= tolerance and max_g_diff <= tolerance

    return FiveWayParityResult(
        passed=passed,
        pair_count=len(pairs),
        max_weight_diff=max_w_diff,
        max_loss_diff=max_l_diff,
        max_grad_diff=max_g_diff,
        mode_weights=mode_weights,
        mode_losses=mode_losses,
    )


def _run_bench_pass(pairs: Sequence[GearCandidatePair], batch_size: int) -> tuple[float, float]:
    norm_cfg = NormPolicyConfig()
    red_cfg = ShardReductionConfig()
    accum_cfg = RankAccumConfig()
    init_w = (0.1, -0.05, 0.2, 0.05, 0.1, -0.04)

    ts_vals = [p.timestamp_ms for p in pairs]
    gate_cfg = WindowGateConfig(min(ts_vals), max(ts_vals), 5000, max(512, batch_size))
    ingest = slice_micro_batches(pairs, gate_cfg, batch_size=batch_size, pad_to_batch=True)
    moments = merge_channel_moments([compute_shard_moments(sl.pairs, norm_cfg) for sl in ingest.slices])

    state = create_accum_state(init_w)
    batch_latencies: list[float] = []
    t_start = time.perf_counter()
    for sl in ingest.slices:
        b_t0 = time.perf_counter()
        normed, _ = normalize_gear_pairs(sl.pairs, norm_cfg, precomputed_moments=moments)
        red = reduce_shard_pairwise(normed, init_w, red_cfg, shard_id=f"b-{sl.slice_index}")
        state = accumulate_reduction(state, red)
        batch_latencies.append((time.perf_counter() - b_t0) * 1000.0)
    apply_accumulated_step(state, accum_cfg)
    total_ms = (time.perf_counter() - t_start) * 1000.0

    batch_latencies.sort()
    p95_idx = min(len(batch_latencies) - 1, int(0.95 * len(batch_latencies)))
    p95_ms = batch_latencies[p95_idx] if batch_latencies else 0.0
    return total_ms, p95_ms


def run_linear_scaling_bench(items: int = 1500, batch_size: int = 50, seed: int = 11) -> BenchMetrics:
    """Measure throughput, P95 batch latency, and tracemalloc peak memory."""
    small_n = max(100, items // 3)
    small_pairs = generate_synthetic_gear_pairs(small_n, seed=seed, include_padding=True)
    large_pairs = generate_synthetic_gear_pairs(items, seed=seed + 1, include_padding=True)

    t_small, _ = _run_bench_pass(small_pairs, batch_size)
    total_ms, p95_ms = _run_bench_pass(large_pairs, batch_size)

    tracemalloc.start()
    try:
        _run_bench_pass(large_pairs, batch_size)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    throughput = (items / (total_ms / 1000.0)) if total_ms > 0 else 0.0
    scaling_ratio = (total_ms / max(t_small, 1e-6)) / (items / small_n)

    return BenchMetrics(
        items=items,
        batch_size=batch_size,
        elapsed_ms=round(total_ms, 3),
        throughput_items_per_sec=round(throughput, 2),
        p95_batch_ms=round(p95_ms, 4),
        peak_memory_kb=round(peak_bytes / 1024.0, 2),
        bytes_per_item=round(peak_bytes / max(1, items), 2),
        linear_scaling_ratio=round(scaling_ratio, 3),
    )


def run_fault_replay(seed: int = 19) -> FaultReplayReport:
    """Replay adversarial numeric, window, padding, and rollback fault scenarios."""
    outcomes: list[FaultScenarioOutcome] = []

    # 1. Large baseline offset resistance
    base_pairs = generate_synthetic_gear_pairs(18, seed=seed)
    shifted_pairs = [
        GearCandidatePair(
            **{
                **p.__dict__,
                "pos_features": tuple(v + 1e8 for v in p.pos_features),
                "neg_features": tuple(v + 1e8 for v in p.neg_features),
            }
        )
        for p in base_pairs
    ]
    norm_cfg = NormPolicyConfig()
    norm_base, _ = normalize_gear_pairs(base_pairs, norm_cfg)
    norm_shift, _ = normalize_gear_pairs(shifted_pairs, norm_cfg)
    shift_err = max(
        abs(a.delta_norm[k] - b.delta_norm[k])
        for a, b in zip(norm_base, norm_shift)
        for k in range(FEATURE_DIM)
    )
    outcomes.append(
        FaultScenarioOutcome("large_offset_shift_invariance", shift_err < 1e-6, f"max_delta_err={shift_err:.2e}")
    )

    # 2. All-padding micro-batch produces zero update
    pad_only = [make_padding_pair(i, "v1.0-baseline", 1000) for i in range(6)]
    norm_pad, pad_stats = normalize_gear_pairs(pad_only, norm_cfg)
    red_pad = reduce_shard_pairwise(norm_pad, (0.2,) * FEATURE_DIM, ShardReductionConfig())
    st_pad, rep_pad = apply_accumulated_step(
        accumulate_reduction(create_accum_state((0.2,) * FEATURE_DIM), red_pad),
        RankAccumConfig(),
    )
    outcomes.append(
        FaultScenarioOutcome(
            "all_padding_zero_update",
            rep_pad.skipped and rep_pad.delta_norm == 0.0 and pad_stats.valid_pair_count == 0,
            f"skipped={rep_pad.skipped}, step={st_pad.step}",
        )
    )

    # 3. Five-way parity with padding and sentinels
    mixed = generate_synthetic_gear_pairs(45, seed=seed + 3, include_padding=True, include_sentinels=True)
    parity = verify_five_way_parity(mixed, seed=seed + 4)
    outcomes.append(
        FaultScenarioOutcome("five_way_parity_mixed", parity.passed, f"max_w_diff={parity.max_weight_diff:.2e}")
    )

    # 4. Policy rollback freezes stale batch submission
    ledger = ReducerWalLedger(":memory:")
    try:
        ledger.activate_policy("v2.0-experimental", expected_revision=1)
        ledger.commit_batch(
            batch_id="REPLAY-V2",
            policy_version="v2.0-experimental",
            payload_digest=compute_payload_digest({"b": 1}),
            expected_revision=2,
            step=1,
            weights=(0.1,) * FEATURE_DIM,
            moments={},
            pair_count=10,
            quarantined_count=0,
            parity_drift=0.0,
            decision="APPROVE",
            metrics={},
        )
        rb = ledger.rollback_policy("v1.0-baseline", expected_revision=3)
        stale_blocked = False
        try:
            ledger.commit_batch(
                batch_id="REPLAY-STALE",
                policy_version="v2.0-experimental",
                payload_digest=compute_payload_digest({"b": 2}),
                expected_revision=rb.new_revision,
                step=2,
                weights=(0.1,) * FEATURE_DIM,
                moments={},
                pair_count=5,
                quarantined_count=0,
                parity_drift=0.0,
                decision="APPROVE",
                metrics={},
            )
        except StalePolicyError:
            stale_blocked = True
        outcomes.append(
            FaultScenarioOutcome(
                "rollback_freezes_stale_policy",
                stale_blocked and rb.frozen_batches == 1,
                f"frozen_batches={rb.frozen_batches}, blocked={stale_blocked}",
            )
        )
    finally:
        ledger.close()

    return FaultReplayReport(
        all_passed=all(item.passed for item in outcomes),
        scenarios=tuple(outcomes),
    )
