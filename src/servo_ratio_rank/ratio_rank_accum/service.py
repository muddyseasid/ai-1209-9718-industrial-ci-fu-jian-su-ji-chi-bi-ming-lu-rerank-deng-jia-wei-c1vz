"""Deterministic gradient accumulation, L2 norm clipping, and versioned step decay."""

from decimal import Decimal, localcontext
import math
from typing import Sequence

from servo_ratio_rank.catalog_shard_red.contracts import ShardReductionSummary
from servo_ratio_rank.ratio_rank_accum.contracts import (
    RankAccumConfig,
    RankAccumState,
    RankStepReport,
)
from servo_ratio_rank.reducer_ckpt_wal.contracts import PolicySnapshot, StalePolicyError


def _verify_accum_policy(
    state: RankAccumState,
    expected_version: str,
    active_policy: PolicySnapshot | None = None,
) -> None:
    if state.frozen:
        raise StalePolicyError(f"accumulator state for policy {state.policy_version} is frozen")
    if state.policy_version != expected_version:
        raise StalePolicyError(
            f"accumulator policy {state.policy_version} mismatches expected {expected_version}"
        )
    if active_policy is not None:
        if active_policy.frozen or not active_policy.active:
            raise StalePolicyError(f"active policy {active_policy.policy_version} is frozen or inactive")
        if active_policy.policy_version != expected_version:
            raise StalePolicyError(
                f"expected policy {expected_version} mismatches active {active_policy.policy_version}"
            )


def create_accum_state(
    weights: Sequence[float],
    policy_version: str = "v1.0-baseline",
    step: int = 0,
    frozen: bool = False,
) -> RankAccumState:
    """Initialize an empty unnormalized gradient accumulator for a weight vector."""
    dim = len(weights)
    if dim == 0:
        raise ValueError("weights must not be empty")
    return RankAccumState(
        weights=tuple(float(w) for w in weights),
        grad_sum=(Decimal(0),) * dim,
        loss_sum=Decimal(0),
        weight_sum=Decimal(0),
        valid_pairs=0,
        step=step,
        policy_version=policy_version,
        frozen=frozen,
    )


def freeze_accum_state(state: RankAccumState) -> RankAccumState:
    """Return a frozen copy of the accumulator state after rollback or retraction."""
    return RankAccumState(
        weights=state.weights,
        grad_sum=state.grad_sum,
        loss_sum=state.loss_sum,
        weight_sum=state.weight_sum,
        valid_pairs=state.valid_pairs,
        step=state.step,
        policy_version=state.policy_version,
        frozen=True,
    )


def compute_effective_lr(config: RankAccumConfig, step: int) -> float:
    """Compute bounded exponential step decay learning rate."""
    if step < 0:
        raise ValueError("step must be >= 0")
    raw_lr = config.base_lr * (config.decay_rate ** step)
    return max(config.min_lr, raw_lr)


def accumulate_reduction(
    state: RankAccumState,
    reduction: ShardReductionSummary,
    active_policy: PolicySnapshot | None = None,
    decimal_precision: int = 50,
) -> RankAccumState:
    """Accumulate an unnormalized shard or micro-batch reduction into state."""
    _verify_accum_policy(state, reduction.policy_version, active_policy=active_policy)
    if reduction.frozen:
        raise StalePolicyError(f"cannot accumulate frozen reduction {reduction.shard_id}")
    if len(reduction.grad_sum) != len(state.weights):
        raise ValueError("reduction gradient dimension does not match accumulator weights")

    with localcontext() as ctx:
        ctx.prec = decimal_precision
        new_grad = tuple(state.grad_sum[k] + reduction.grad_sum[k] for k in range(len(state.weights)))
        new_loss = state.loss_sum + reduction.loss_sum
        new_weight = state.weight_sum + reduction.weight_sum

    return RankAccumState(
        weights=state.weights,
        grad_sum=new_grad,
        loss_sum=new_loss,
        weight_sum=new_weight,
        valid_pairs=state.valid_pairs + reduction.valid_pairs,
        step=state.step,
        policy_version=state.policy_version,
        frozen=False,
    )


def apply_accumulated_step(
    state: RankAccumState,
    config: RankAccumConfig,
    active_policy: PolicySnapshot | None = None,
) -> tuple[RankAccumState, RankStepReport]:
    """Normalize accumulated gradients once, apply L2 clipping and decay step."""
    _verify_accum_policy(state, config.policy_version, active_policy=active_policy)
    dim = len(state.weights)
    lr = compute_effective_lr(config, state.step)

    if state.valid_pairs == 0 or state.weight_sum <= Decimal(0):
        reset_state = RankAccumState(
            weights=state.weights,
            grad_sum=(Decimal(0),) * dim,
            loss_sum=Decimal(0),
            weight_sum=Decimal(0),
            valid_pairs=0,
            step=state.step,
            policy_version=state.policy_version,
            frozen=False,
        )
        report = RankStepReport(
            policy_version=state.policy_version,
            step_before=state.step,
            step_after=state.step,
            learning_rate=lr,
            grad_l2_norm=0.0,
            clipped=False,
            mean_loss=0.0,
            valid_pairs=0,
            skipped=True,
            delta_norm=0.0,
        )
        return reset_state, report

    with localcontext() as ctx:
        ctx.prec = config.decimal_precision
        mean_loss = float(state.loss_sum / state.weight_sum)
        mean_grad = [
            float(state.grad_sum[k] / state.weight_sum) + config.l2_reg * state.weights[k]
            for k in range(dim)
        ]

    grad_norm = math.sqrt(sum(g * g for g in mean_grad))
    clipped = False
    if grad_norm > config.clip_norm and grad_norm > 0.0:
        scale = config.clip_norm / grad_norm
        mean_grad = [g * scale for g in mean_grad]
        clipped = True

    new_weights = tuple(state.weights[k] - lr * mean_grad[k] for k in range(dim))
    delta_norm = math.sqrt(sum((new_weights[k] - state.weights[k]) ** 2 for k in range(dim)))

    next_state = RankAccumState(
        weights=new_weights,
        grad_sum=(Decimal(0),) * dim,
        loss_sum=Decimal(0),
        weight_sum=Decimal(0),
        valid_pairs=0,
        step=state.step + 1,
        policy_version=state.policy_version,
        frozen=False,
    )
    report = RankStepReport(
        policy_version=state.policy_version,
        step_before=state.step,
        step_after=state.step + 1,
        learning_rate=lr,
        grad_l2_norm=grad_norm,
        clipped=clipped,
        mean_loss=mean_loss,
        valid_pairs=state.valid_pairs,
        skipped=False,
        delta_norm=delta_norm,
    )
    return next_state, report
