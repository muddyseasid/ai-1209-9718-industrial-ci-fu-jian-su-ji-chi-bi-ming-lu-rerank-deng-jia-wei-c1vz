"""Anchor-shifted Decimal moment estimation, zero masking, and sentinel isolation."""

from decimal import Decimal, localcontext
import math
from typing import Iterable, Sequence

from servo_ratio_rank.backlash_pad_norm.contracts import (
    ChannelMoment,
    NormalizedBatchStats,
    NormalizedGearPair,
    NormPolicyConfig,
)
from servo_ratio_rank.gear_query_batch.contracts import FEATURE_DIM, GearCandidatePair
from servo_ratio_rank.reducer_ckpt_wal.contracts import PolicySnapshot, StalePolicyError

DECIMAL_PREC = 50


def _assert_policy_active(active_policy: PolicySnapshot | None, expected_version: str) -> None:
    if active_policy is None:
        return
    if active_policy.frozen or not active_policy.active:
        raise StalePolicyError(f"policy {active_policy.policy_version} is frozen or inactive")
    if active_policy.policy_version != expected_version:
        raise StalePolicyError(
            f"normalization policy {expected_version} mismatches active {active_policy.policy_version}"
        )


def _is_valid_coord(value: float, config: NormPolicyConfig) -> bool:
    if not math.isfinite(value):
        return False
    if abs(value) > config.max_abs_feature:
        return False
    for sentinel in config.sentinels:
        if value == sentinel:
            return False
    return True


def compute_shard_moments(
    pairs: Iterable[GearCandidatePair],
    config: NormPolicyConfig,
    active_policy: PolicySnapshot | None = None,
) -> tuple[ChannelMoment, ...]:
    """Compute anchor-shifted Decimal feature moments over non-padding, valid coordinates."""
    _assert_policy_active(active_policy, config.policy_version)
    ordered = sorted(pairs, key=lambda p: p.canonical_key())
    anchors: list[Decimal | None] = [None] * FEATURE_DIM
    counts = [0] * FEATURE_DIM
    sum_shifted = [Decimal(0)] * FEATURE_DIM
    sum_sq_shifted = [Decimal(0)] * FEATURE_DIM

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        for pair in ordered:
            if pair.is_padding:
                continue
            if pair.policy_version != config.policy_version:
                raise StalePolicyError(
                    f"pair {pair.pair_id} policy {pair.policy_version} mismatches {config.policy_version}"
                )
            for vec in (pair.pos_features, pair.neg_features):
                for idx in range(FEATURE_DIM):
                    raw_val = vec[idx]
                    if not _is_valid_coord(raw_val, config):
                        continue
                    dec_val = Decimal.from_float(raw_val)
                    if anchors[idx] is None:
                        anchors[idx] = dec_val
                    shifted = dec_val - anchors[idx]
                    counts[idx] += 1
                    sum_shifted[idx] += shifted
                    sum_sq_shifted[idx] += shifted * shifted

        moments: list[ChannelMoment] = []
        for idx in range(FEATURE_DIM):
            n = counts[idx]
            if n == 0 or anchors[idx] is None:
                moments.append(ChannelMoment(channel_index=idx, count=0, mean=Decimal(0), m2=Decimal(0)))
            else:
                n_dec = Decimal(n)
                mean_dec = anchors[idx] + (sum_shifted[idx] / n_dec)
                m2_dec = sum_sq_shifted[idx] - (sum_shifted[idx] * sum_shifted[idx]) / n_dec
                if m2_dec < Decimal(0):
                    m2_dec = Decimal(0)
                moments.append(ChannelMoment(channel_index=idx, count=n, mean=mean_dec, m2=m2_dec))
    return tuple(moments)


def merge_channel_moments(
    shard_moments_list: Sequence[tuple[ChannelMoment, ...]],
) -> tuple[ChannelMoment, ...]:
    """Associatively combine shifted channel moment summaries from multiple shards."""
    if not shard_moments_list:
        return tuple(ChannelMoment(i, 0, Decimal(0), Decimal(0)) for i in range(FEATURE_DIM))

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        merged: list[ChannelMoment] = []
        for idx in range(FEATURE_DIM):
            total_n = 0
            cur_mean = Decimal(0)
            cur_m2 = Decimal(0)
            for shard_moments in shard_moments_list:
                part = shard_moments[idx]
                if part.count == 0:
                    continue
                if total_n == 0:
                    total_n = part.count
                    cur_mean = part.mean
                    cur_m2 = part.m2
                    continue
                new_n = total_n + part.count
                delta = part.mean - cur_mean
                cur_mean = cur_mean + delta * (Decimal(part.count) / Decimal(new_n))
                cur_m2 = cur_m2 + part.m2 + delta * delta * (Decimal(total_n * part.count) / Decimal(new_n))
                total_n = new_n
            merged.append(ChannelMoment(channel_index=idx, count=total_n, mean=cur_mean, m2=cur_m2))
        return tuple(merged)


def finalize_channel_scales(
    moments: tuple[ChannelMoment, ...],
    config: NormPolicyConfig,
    valid_pair_count: int = 0,
    padding_pair_count: int = 0,
    isolated_sentinel_coords: int = 0,
) -> NormalizedBatchStats:
    """Derive channel centers and floor-protected scale divisors."""
    floor_dec = Decimal.from_float(config.min_scale_floor)
    means: list[Decimal] = []
    scales: list[Decimal] = []
    zero_var: list[int] = []

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        for idx in range(FEATURE_DIM):
            m = moments[idx]
            means.append(m.mean)
            if m.count <= 1:
                scales.append(floor_dec)
                zero_var.append(idx)
                continue
            variance = m.m2 / Decimal(m.count)
            std = variance.sqrt() if variance > Decimal(0) else Decimal(0)
            if std <= floor_dec:
                scales.append(floor_dec)
                zero_var.append(idx)
            else:
                scales.append(std)

    return NormalizedBatchStats(
        policy_version=config.policy_version,
        means=tuple(means),
        scales=tuple(scales),
        valid_pair_count=valid_pair_count,
        padding_pair_count=padding_pair_count,
        isolated_sentinel_coords=isolated_sentinel_coords,
        zero_variance_channels=tuple(zero_var),
    )


def _clamp_z(val: float, limit: float) -> float:
    if val > limit:
        return limit
    if val < -limit:
        return -limit
    return val


def _padding_norm_pair(pair: GearCandidatePair, policy_version: str) -> NormalizedGearPair:
    zeros = (0.0,) * FEATURE_DIM
    return NormalizedGearPair(
        pair_id=pair.pair_id, query_id=pair.query_id, pos_sku=pair.pos_sku, neg_sku=pair.neg_sku,
        catalog_shard=pair.catalog_shard, policy_version=policy_version, pos_norm=zeros, neg_norm=zeros,
        delta_norm=zeros, pad_mask=0.0, pair_weight=0.0, gear_ratio=0.0, nominal_torque_nm=0.0,
        nominal_backlash_arcmin=0.0, usable=False, isolated_coords=0,
    )


def normalize_gear_pairs(
    pairs: Iterable[GearCandidatePair],
    config: NormPolicyConfig,
    precomputed_moments: tuple[ChannelMoment, ...] | None = None,
    active_policy: PolicySnapshot | None = None,
) -> tuple[tuple[NormalizedGearPair, ...], NormalizedBatchStats]:
    """Normalize candidate pairs with zero masking for padding slots and sentinel isolation."""
    _assert_policy_active(active_policy, config.policy_version)
    pair_list = list(pairs)
    moments = precomputed_moments if precomputed_moments is not None else compute_shard_moments(pair_list, config, active_policy=active_policy)
    base_stats = finalize_channel_scales(moments, config)
    prelim_scales = base_stats.scales

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        normalized: list[NormalizedGearPair] = []
        valid_count = 0
        padding_count = 0
        isolated_total = 0

        for pair in pair_list:
            if pair.policy_version != config.policy_version and not pair.is_padding:
                raise StalePolicyError(f"pair {pair.pair_id} policy {pair.policy_version} mismatches {config.policy_version}")
            if pair.is_padding:
                padding_count += 1
                normalized.append(_padding_norm_pair(pair, config.policy_version))
                continue

            pos_scaled, neg_scaled, delta_scaled = [], [], []
            isolated_here = 0
            usable_coords = 0
            for idx in range(FEATURE_DIM):
                p_raw, n_raw = pair.pos_features[idx], pair.neg_features[idx]
                p_ok, n_ok = _is_valid_coord(p_raw, config), _is_valid_coord(n_raw, config)
                isolated_here += int(not p_ok) + int(not n_ok)
                if p_ok and n_ok:
                    p_z = _clamp_z(float((Decimal.from_float(p_raw) - moments[idx].mean) / prelim_scales[idx]), config.z_clip)
                    n_z = _clamp_z(float((Decimal.from_float(n_raw) - moments[idx].mean) / prelim_scales[idx]), config.z_clip)
                    pos_scaled.append(p_z)
                    neg_scaled.append(n_z)
                    delta_scaled.append(p_z - n_z)
                    usable_coords += 1
                else:
                    pos_scaled.append(0.0)
                    neg_scaled.append(0.0)
                    delta_scaled.append(0.0)

            isolated_total += isolated_here
            is_usable = usable_coords > 0 and pair.pair_weight > 0.0
            valid_count += int(is_usable)
            normalized.append(
                NormalizedGearPair(
                    pair_id=pair.pair_id, query_id=pair.query_id, pos_sku=pair.pos_sku, neg_sku=pair.neg_sku,
                    catalog_shard=pair.catalog_shard, policy_version=pair.policy_version,
                    pos_norm=tuple(pos_scaled), neg_norm=tuple(neg_scaled), delta_norm=tuple(delta_scaled),
                    pad_mask=1.0 if is_usable else 0.0, pair_weight=pair.pair_weight if is_usable else 0.0,
                    gear_ratio=pair.gear_ratio, nominal_torque_nm=pair.nominal_torque_nm,
                    nominal_backlash_arcmin=pair.nominal_backlash_arcmin, usable=is_usable, isolated_coords=isolated_here,
                )
            )

    stats = NormalizedBatchStats(
        policy_version=config.policy_version, means=base_stats.means, scales=base_stats.scales,
        valid_pair_count=valid_count, padding_pair_count=padding_count,
        isolated_sentinel_coords=isolated_total, zero_variance_channels=base_stats.zero_variance_channels,
    )
    return tuple(normalized), stats
