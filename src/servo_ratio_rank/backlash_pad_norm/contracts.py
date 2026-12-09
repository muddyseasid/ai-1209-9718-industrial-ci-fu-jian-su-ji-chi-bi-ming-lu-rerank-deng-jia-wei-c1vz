"""Data contracts for feature normalization and negative-slot zero masking."""

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class NormPolicyConfig:
    """Configuration for feature scaling, sentinel filtering, and policy binding."""

    policy_version: str = "v1.0-baseline"
    min_scale_floor: float = 1e-8
    max_abs_feature: float = 1e13
    z_clip: float = 20.0
    sentinels: tuple[float, ...] = (-9999.0, -999.0, -999.9, 1e30, -1e30)

    def __post_init__(self) -> None:
        if self.min_scale_floor <= 0.0:
            raise ValueError("min_scale_floor must be > 0")
        if self.max_abs_feature <= 0.0:
            raise ValueError("max_abs_feature must be > 0")
        if self.z_clip <= 0.0:
            raise ValueError("z_clip must be > 0")


@dataclass(frozen=True)
class ChannelMoment:
    """Mergeable shifted-anchor moment summary for a single feature channel."""

    channel_index: int
    count: int
    mean: Decimal
    m2: Decimal


@dataclass(frozen=True)
class NormalizedBatchStats:
    """Finalized channel centers, scales, and isolation diagnostics."""

    policy_version: str
    means: tuple[Decimal, ...]
    scales: tuple[Decimal, ...]
    valid_pair_count: int
    padding_pair_count: int
    isolated_sentinel_coords: int
    zero_variance_channels: tuple[int, ...]


@dataclass(frozen=True)
class NormalizedGearPair:
    """Normalized candidate pair with explicit padding mask and delta features."""

    pair_id: str
    query_id: str
    pos_sku: str
    neg_sku: str
    catalog_shard: str
    policy_version: str
    pos_norm: tuple[float, ...]
    neg_norm: tuple[float, ...]
    delta_norm: tuple[float, ...]
    pad_mask: float
    pair_weight: float
    gear_ratio: float
    nominal_torque_nm: float
    nominal_backlash_arcmin: float
    usable: bool
    isolated_coords: int

    def canonical_key(self) -> tuple[str, str, str, str]:
        """Return canonical ordering key matching source pair."""
        return (self.query_id, self.pos_sku, self.neg_sku, self.pair_id)
