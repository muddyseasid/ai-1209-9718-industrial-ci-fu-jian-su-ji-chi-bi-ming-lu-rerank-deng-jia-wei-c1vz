"""Feature scaling, negative-slot zero masking, and missing-spec isolation."""

from servo_ratio_rank.backlash_pad_norm.contracts import (
    ChannelMoment,
    NormalizedBatchStats,
    NormalizedGearPair,
    NormPolicyConfig,
)
from servo_ratio_rank.backlash_pad_norm.service import (
    compute_shard_moments,
    finalize_channel_scales,
    merge_channel_moments,
    normalize_gear_pairs,
)

__all__ = [
    "ChannelMoment",
    "NormPolicyConfig",
    "NormalizedBatchStats",
    "NormalizedGearPair",
    "compute_shard_moments",
    "finalize_channel_scales",
    "merge_channel_moments",
    "normalize_gear_pairs",
]
