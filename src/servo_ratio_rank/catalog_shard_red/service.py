"""Canonical-key Decimal pairwise logistic gradient and loss reduction."""

from decimal import Decimal, localcontext
import math
from typing import Iterable, Sequence

from servo_ratio_rank.backlash_pad_norm.contracts import NormalizedGearPair
from servo_ratio_rank.catalog_shard_red.contracts import (
    PairwiseSampleDiag,
    ShardReductionConfig,
    ShardReductionSummary,
)
from servo_ratio_rank.reducer_ckpt_wal.contracts import PolicySnapshot, StalePolicyError


def _verify_policy(active_policy: PolicySnapshot | None, version: str) -> None:
    if active_policy is None:
        return
    if active_policy.frozen or not active_policy.active:
        raise StalePolicyError(f"policy {active_policy.policy_version} is frozen or inactive")
    if active_policy.policy_version != version:
        raise StalePolicyError(f"shard policy {version} mismatches active {active_policy.policy_version}")


def safe_pairwise_logistic(logit: float) -> tuple[float, float]:
    """Evaluate pairwise softplus loss ln(1 + exp(-z)) and error prob 1 / (1 + exp(z)) safely."""
    if not math.isfinite(logit):
        raise ValueError("logit must be finite")
    if logit >= 0.0:
        exp_neg = math.exp(-logit)
        loss = math.log1p(exp_neg)
        err_prob = exp_neg / (1.0 + exp_neg)
        return loss, err_prob
    if logit < -709.0:
        return -logit, 1.0
    exp_pos = math.exp(logit)
    loss = -logit + math.log1p(exp_pos)
    err_prob = 1.0 / (1.0 + exp_pos)
    return loss, err_prob


def partition_by_catalog_shard(
    pairs: Iterable[NormalizedGearPair],
) -> dict[str, tuple[NormalizedGearPair, ...]]:
    """Group normalized pairs deterministically by catalog_shard."""
    buckets: dict[str, list[NormalizedGearPair]] = {}
    for pair in pairs:
        buckets.setdefault(pair.catalog_shard, []).append(pair)
    return {
        shard: tuple(sorted(items, key=lambda p: p.canonical_key()))
        for shard, items in sorted(buckets.items())
    }


def reduce_shard_pairwise(
    pairs: Iterable[NormalizedGearPair],
    weights: Sequence[float],
    config: ShardReductionConfig,
    shard_id: str = "global",
    active_policy: PolicySnapshot | None = None,
    weight_overrides: dict[str, float] | None = None,
) -> ShardReductionSummary:
    """Reduce pairwise logistic loss and unnormalized gradients in canonical key order."""
    _verify_policy(active_policy, config.policy_version)
    dim = len(weights)
    if dim == 0:
        raise ValueError("weights must be non-empty")

    ordered = sorted(pairs, key=lambda p: p.canonical_key())
    with localcontext() as ctx:
        ctx.prec = config.decimal_precision
        grad_acc = [Decimal(0)] * dim
        loss_acc = Decimal(0)
        weight_acc = Decimal(0)
        valid_count = 0
        padding_count = 0
        diagnostics: list[PairwiseSampleDiag] = []

        dec_weights = [Decimal.from_float(float(w)) for w in weights]

        for pair in ordered:
            if pair.policy_version != config.policy_version and pair.usable:
                raise StalePolicyError(
                    f"pair {pair.pair_id} policy {pair.policy_version} mismatches {config.policy_version}"
                )
            if not pair.usable or pair.pad_mask == 0.0:
                padding_count += 1
                continue
            if len(pair.delta_norm) != dim:
                raise ValueError(f"pair {pair.pair_id} delta dimension {len(pair.delta_norm)} != {dim}")

            eff_weight = pair.pair_weight
            if weight_overrides is not None and pair.pair_id in weight_overrides:
                eff_weight = max(0.0, float(weight_overrides[pair.pair_id]))
            if eff_weight <= 0.0:
                continue

            logit_dec = sum(dec_weights[k] * Decimal.from_float(pair.delta_norm[k]) for k in range(dim))
            logit = float(logit_dec)
            loss_val, err_prob = safe_pairwise_logistic(logit)
            scale_dec = Decimal.from_float(-eff_weight * err_prob)
            for k in range(dim):
                grad_acc[k] += scale_dec * Decimal.from_float(pair.delta_norm[k])
            w_dec = Decimal.from_float(eff_weight)
            loss_acc += w_dec * Decimal.from_float(loss_val)
            weight_acc += w_dec
            valid_count += 1
            diagnostics.append(
                PairwiseSampleDiag(
                    pair_id=pair.pair_id,
                    catalog_shard=pair.catalog_shard,
                    logit=logit,
                    loss=loss_val,
                    residual_prob=err_prob,
                    gear_ratio=pair.gear_ratio,
                    nominal_torque_nm=pair.nominal_torque_nm,
                    nominal_backlash_arcmin=pair.nominal_backlash_arcmin,
                    effective_weight=eff_weight,
                )
            )

    return ShardReductionSummary(
        shard_id=shard_id,
        policy_version=config.policy_version,
        grad_sum=tuple(grad_acc),
        loss_sum=loss_acc,
        weight_sum=weight_acc,
        valid_pairs=valid_count,
        padding_pairs=padding_count,
        pair_diagnostics=tuple(diagnostics),
        frozen=False,
    )


def merge_shard_reductions(
    shards: Sequence[ShardReductionSummary],
    policy_version: str,
    decimal_precision: int = 50,
    active_policy: PolicySnapshot | None = None,
) -> ShardReductionSummary:
    """Deterministically combine unnormalized shard reductions into a global reduction."""
    _verify_policy(active_policy, policy_version)
    if not shards:
        raise ValueError("shards must not be empty")

    dim = len(shards[0].grad_sum)
    ordered_shards = sorted(shards, key=lambda s: s.shard_id)

    with localcontext() as ctx:
        ctx.prec = decimal_precision
        grad_acc = [Decimal(0)] * dim
        loss_acc = Decimal(0)
        weight_acc = Decimal(0)
        valid_total = 0
        padding_total = 0
        all_diags: list[PairwiseSampleDiag] = []

        for shard in ordered_shards:
            if shard.frozen:
                raise StalePolicyError(f"shard reduction {shard.shard_id} is frozen")
            if shard.policy_version != policy_version:
                raise StalePolicyError(
                    f"shard {shard.shard_id} policy {shard.policy_version} mismatches {policy_version}"
                )
            if len(shard.grad_sum) != dim:
                raise ValueError("shard gradient dimensions do not match")
            for k in range(dim):
                grad_acc[k] += shard.grad_sum[k]
            loss_acc += shard.loss_sum
            weight_acc += shard.weight_sum
            valid_total += shard.valid_pairs
            padding_total += shard.padding_pairs
            all_diags.extend(shard.pair_diagnostics)

    all_diags.sort(key=lambda d: d.pair_id)
    return ShardReductionSummary(
        shard_id="merged",
        policy_version=policy_version,
        grad_sum=tuple(grad_acc),
        loss_sum=loss_acc,
        weight_sum=weight_acc,
        valid_pairs=valid_total,
        padding_pairs=padding_total,
        pair_diagnostics=tuple(all_diags),
        frozen=False,
    )
