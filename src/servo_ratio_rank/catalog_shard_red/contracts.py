"""Data contracts for pairwise logistic ranking reduction across catalog shards."""

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class ShardReductionConfig:
    """Configuration for canonical-key pairwise logistic gradient reduction."""

    policy_version: str = "v1.0-baseline"
    decimal_precision: int = 50
    logit_bound: float = 500.0

    def __post_init__(self) -> None:
        if self.decimal_precision < 28:
            raise ValueError("decimal_precision must be >= 28")
        if self.logit_bound <= 0.0:
            raise ValueError("logit_bound must be > 0")


@dataclass(frozen=True)
class PairwiseSampleDiag:
    """Per-pair pairwise ranking loss and residual diagnostics."""

    pair_id: str
    catalog_shard: str
    logit: float
    loss: float
    residual_prob: float
    gear_ratio: float
    nominal_torque_nm: float
    nominal_backlash_arcmin: float
    effective_weight: float


@dataclass(frozen=True)
class ShardReductionSummary:
    """Unnormalized high-precision Decimal reduction output for a catalog shard."""

    shard_id: str
    policy_version: str
    grad_sum: tuple[Decimal, ...]
    loss_sum: Decimal
    weight_sum: Decimal
    valid_pairs: int
    padding_pairs: int
    pair_diagnostics: tuple[PairwiseSampleDiag, ...]
    frozen: bool = False

    def mean_loss(self) -> float:
        """Return weight-normalized mean pairwise logistic loss."""
        if self.weight_sum <= Decimal(0):
            return 0.0
        return float(self.loss_sum / self.weight_sum)
