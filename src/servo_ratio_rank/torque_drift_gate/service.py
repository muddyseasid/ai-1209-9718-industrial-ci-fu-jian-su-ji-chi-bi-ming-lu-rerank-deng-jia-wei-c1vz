"""Anomalous catalog shard quarantine, long-tail preservation, and release gating."""

from decimal import Decimal, localcontext
import math
from typing import Sequence

from servo_ratio_rank.catalog_shard_red.contracts import PairwiseSampleDiag, ShardReductionSummary
from servo_ratio_rank.ratio_rank_accum.contracts import RankStepReport
from servo_ratio_rank.reducer_ckpt_wal.contracts import PolicySnapshot, StalePolicyError
from servo_ratio_rank.torque_drift_gate.contracts import (
    DriftGateDecision,
    DriftGatePolicy,
    ShardAnomalySummary,
)


def _assert_gate_policy(
    policy: DriftGatePolicy,
    reduction: ShardReductionSummary,
    active_policy: PolicySnapshot | None,
) -> None:
    if reduction.frozen:
        raise StalePolicyError("cannot gate a frozen shard reduction")
    if reduction.policy_version != policy.policy_version:
        raise StalePolicyError(
            f"reduction policy {reduction.policy_version} mismatches gate {policy.policy_version}"
        )
    if active_policy is not None:
        if active_policy.frozen or not active_policy.active:
            raise StalePolicyError(f"active policy {active_policy.policy_version} is frozen or inactive")
        if active_policy.policy_version != policy.policy_version:
            raise StalePolicyError(
                f"gate policy {policy.policy_version} mismatches active {active_policy.policy_version}"
            )


def _shifted_loss_center_and_scale(diags: Sequence[PairwiseSampleDiag]) -> tuple[float, float]:
    """Compute shifted loss mean and standard deviation without catastrophic cancellation."""
    if not diags:
        return 0.0, 1.0
    losses = [d.loss for d in diags]
    with localcontext() as ctx:
        ctx.prec = 40
        anchor = Decimal.from_float(losses[0])
        shifted = [Decimal.from_float(v) - anchor for v in losses]
        n_dec = Decimal(len(losses))
        s_sum = sum(shifted, Decimal(0))
        s_sq = sum((v * v for v in shifted), Decimal(0))
        mean_dec = anchor + (s_sum / n_dec)
        var_dec = max(Decimal(0), (s_sq / n_dec) - (s_sum * s_sum) / (n_dec * n_dec))
        scale = max(float(var_dec.sqrt()), 1e-6)
        return float(mean_dec), scale


def score_shard_anomalies(
    diags: Sequence[PairwiseSampleDiag],
    policy: DriftGatePolicy,
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    tuple[ShardAnomalySummary, ...],
    dict[str, float],
]:
    """Classify catalog shard observations into clean, tail-downweighted, or quarantined."""
    mean_loss, std_loss = _shifted_loss_center_and_scale(diags)
    quarantined_pairs: list[str] = []
    downweighted_pairs: list[str] = []
    quarantined_shards_set: set[str] = set()
    overrides: dict[str, float] = {}
    by_shard: dict[str, list[tuple[PairwiseSampleDiag, str]]] = {}

    for diag in sorted(diags, key=lambda d: d.pair_id):
        loss_z = abs(diag.loss - mean_loss) / std_loss
        is_long_tail = (
            diag.gear_ratio >= policy.long_tail_ratio_min
            and diag.nominal_backlash_arcmin <= policy.backlash_spike_arcmin
        )
        has_backlash_fault = diag.nominal_backlash_arcmin > policy.backlash_spike_arcmin
        has_torque_fault = diag.nominal_torque_nm > policy.torque_spike_nm and not is_long_tail
        has_residual_fault = loss_z > policy.residual_z_quarantine and not is_long_tail

        if has_backlash_fault or has_torque_fault or has_residual_fault:
            status = "QUARANTINED"
            quarantined_pairs.append(diag.pair_id)
            quarantined_shards_set.add(diag.catalog_shard)
            overrides[diag.pair_id] = 0.0
        elif is_long_tail and (loss_z > 2.0 or diag.nominal_torque_nm > policy.torque_spike_nm * 0.85):
            status = "DOWNWEIGHTED"
            downweighted_pairs.append(diag.pair_id)
            overrides[diag.pair_id] = max(0.05, diag.effective_weight * policy.tail_downweight)
        else:
            status = "CLEAN"
            overrides[diag.pair_id] = diag.effective_weight
        by_shard.setdefault(diag.catalog_shard, []).append((diag, status))

    summaries: list[ShardAnomalySummary] = []
    for shard, entries in sorted(by_shard.items()):
        summaries.append(
            ShardAnomalySummary(
                catalog_shard=shard,
                total_pairs=len(entries),
                quarantined_pairs=sum(1 for _, st in entries if st == "QUARANTINED"),
                downweighted_pairs=sum(1 for _, st in entries if st == "DOWNWEIGHTED"),
                max_torque_nm=max(d.nominal_torque_nm for d, _ in entries),
                max_backlash_arcmin=max(d.nominal_backlash_arcmin for d, _ in entries),
                max_loss=max(d.loss for d, _ in entries),
            )
        )

    return (
        tuple(sorted(quarantined_shards_set)),
        tuple(quarantined_pairs),
        tuple(downweighted_pairs),
        tuple(summaries),
        overrides,
    )


def evaluate_torque_drift_gate(
    reduction: ShardReductionSummary,
    step_report: RankStepReport,
    parity_drift: float,
    policy: DriftGatePolicy,
    active_policy: PolicySnapshot | None = None,
) -> DriftGateDecision:
    """Decide release approval based on parity drift, shard anomalies, and policy state."""
    _assert_gate_policy(policy, reduction, active_policy)
    if not math.isfinite(parity_drift) or parity_drift < 0.0:
        raise ValueError("parity_drift must be finite and non-negative")

    q_shards, q_pairs, tail_pairs, summaries, overrides = score_shard_anomalies(
        reduction.pair_diagnostics,
        policy,
    )
    total_diags = len(reduction.pair_diagnostics)
    q_ratio = len(q_pairs) / total_diags if total_diags > 0 else 0.0

    if parity_drift > policy.max_parity_drift:
        decision = "REJECT_DRIFT"
        approved = False
    elif q_ratio > policy.max_quarantine_ratio:
        decision = "HOLD_QUARANTINE"
        approved = False
    else:
        decision = "APPROVE"
        approved = True

    return DriftGateDecision(
        policy_version=policy.policy_version,
        decision=decision,
        approved=approved,
        parity_drift=parity_drift,
        quarantine_ratio=q_ratio,
        quarantined_shards=q_shards,
        quarantined_pairs=q_pairs,
        downweighted_tail_pairs=tail_pairs,
        shard_summaries=summaries,
        weight_overrides=overrides,
        step_delta_norm=step_report.delta_norm,
    )
