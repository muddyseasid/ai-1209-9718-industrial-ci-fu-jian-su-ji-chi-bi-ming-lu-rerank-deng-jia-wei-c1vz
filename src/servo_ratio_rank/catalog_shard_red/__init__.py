"""Canonical-key Decimal pairwise logistic ranking loss and shard reduction."""

from servo_ratio_rank.catalog_shard_red.contracts import (
    PairwiseSampleDiag,
    ShardReductionConfig,
    ShardReductionSummary,
)
from servo_ratio_rank.catalog_shard_red.service import (
    merge_shard_reductions,
    partition_by_catalog_shard,
    reduce_shard_pairwise,
    safe_pairwise_logistic,
)

__all__ = [
    "PairwiseSampleDiag",
    "ShardReductionConfig",
    "ShardReductionSummary",
    "merge_shard_reductions",
    "partition_by_catalog_shard",
    "reduce_shard_pairwise",
    "safe_pairwise_logistic",
]
