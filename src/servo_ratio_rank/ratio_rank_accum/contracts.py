"""Data contracts for ranking weight accumulation and step scheduling."""

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class RankAccumConfig:
    """Hyperparameters for regularized weight updates, clipping, and decay."""

    policy_version: str = "v1.0-baseline"
    base_lr: float = 0.06
    decay_rate: float = 0.96
    min_lr: float = 0.0001
    l2_reg: float = 0.0001
    clip_norm: float = 4.0
    decimal_precision: int = 50

    def __post_init__(self) -> None:
        if self.base_lr <= 0.0:
            raise ValueError("base_lr must be > 0")
        if not (0.0 < self.decay_rate <= 1.0):
            raise ValueError("decay_rate must be in (0, 1]")
        if self.min_lr <= 0.0:
            raise ValueError("min_lr must be > 0")
        if self.l2_reg < 0.0:
            raise ValueError("l2_reg must be >= 0")
        if self.clip_norm <= 0.0:
            raise ValueError("clip_norm must be > 0")


@dataclass(frozen=True)
class RankAccumState:
    """Mutable-step accumulator snapshot holding unnormalized Decimal sums."""

    weights: tuple[float, ...]
    grad_sum: tuple[Decimal, ...]
    loss_sum: Decimal
    weight_sum: Decimal
    valid_pairs: int
    step: int
    policy_version: str
    frozen: bool = False


@dataclass(frozen=True)
class RankStepReport:
    """Diagnostics emitted after applying or skipping an accumulated weight update."""

    policy_version: str
    step_before: int
    step_after: int
    learning_rate: float
    grad_l2_norm: float
    clipped: bool
    mean_loss: float
    valid_pairs: int
    skipped: bool
    delta_norm: float
