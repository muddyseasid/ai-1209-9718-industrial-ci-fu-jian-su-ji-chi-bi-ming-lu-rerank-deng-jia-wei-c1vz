"""Data contracts for torque/backlash drift checks and catalog shard quarantine."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DriftGatePolicy:
    """Thresholds for parity drift gating, shard quarantine, and long-tail preservation."""

    policy_version: str = "v1.0-baseline"
    max_parity_drift: float = 1e-8
    torque_spike_nm: float = 4500.0
    backlash_spike_arcmin: float = 45.0
    residual_z_quarantine: float = 5.5
    long_tail_ratio_min: float = 40.0
    tail_downweight: float = 0.65
    max_quarantine_ratio: float = 0.35

    def __post_init__(self) -> None:
        if self.max_parity_drift < 0.0:
            raise ValueError("max_parity_drift must be >= 0")
        if self.torque_spike_nm <= 0.0 or self.backlash_spike_arcmin <= 0.0:
            raise ValueError("spike thresholds must be > 0")
        if not (0.0 < self.tail_downweight <= 1.0):
            raise ValueError("tail_downweight must be in (0, 1]")
        if not (0.0 <= self.max_quarantine_ratio <= 1.0):
            raise ValueError("max_quarantine_ratio must be in [0, 1]")


@dataclass(frozen=True)
class ShardAnomalySummary:
    """Per-catalog-shard quarantine and tail-preservation breakdown."""

    catalog_shard: str
    total_pairs: int
    quarantined_pairs: int
    downweighted_pairs: int
    max_torque_nm: float
    max_backlash_arcmin: float
    max_loss: float


@dataclass(frozen=True)
class DriftGateDecision:
    """Release gate verdict with weight overrides for clean re-reduction."""

    policy_version: str
    decision: str
    approved: bool
    parity_drift: float
    quarantine_ratio: float
    quarantined_shards: tuple[str, ...]
    quarantined_pairs: tuple[str, ...]
    downweighted_tail_pairs: tuple[str, ...]
    shard_summaries: tuple[ShardAnomalySummary, ...]
    weight_overrides: dict[str, float]
    step_delta_norm: float
