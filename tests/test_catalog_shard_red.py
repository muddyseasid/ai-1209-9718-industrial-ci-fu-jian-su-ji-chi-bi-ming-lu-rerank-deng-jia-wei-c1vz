import math
import random
import unittest

from servo_ratio_rank.backlash_pad_norm.contracts import NormalizedGearPair
from servo_ratio_rank.catalog_shard_red.contracts import ShardReductionConfig
from servo_ratio_rank.catalog_shard_red.service import (
    merge_shard_reductions,
    partition_by_catalog_shard,
    reduce_shard_pairwise,
    safe_pairwise_logistic,
)
from servo_ratio_rank.reducer_ckpt_wal.contracts import PolicySnapshot, StalePolicyError


def _norm_pair(
    pair_id: str,
    shard: str,
    delta: tuple[float, ...],
    usable: bool = True,
    weight: float = 1.0,
) -> NormalizedGearPair:
    return NormalizedGearPair(
        pair_id=pair_id,
        query_id=f"Q-{pair_id}",
        pos_sku=f"PGX-{pair_id}",
        neg_sku=f"PLE-{pair_id}",
        catalog_shard=shard,
        policy_version="v1.0-baseline",
        pos_norm=delta,
        neg_norm=(0.0,) * 6,
        delta_norm=delta,
        pad_mask=1.0 if usable else 0.0,
        pair_weight=weight if usable else 0.0,
        gear_ratio=16.0,
        nominal_torque_nm=300.0,
        nominal_backlash_arcmin=3.0,
        usable=usable,
        isolated_coords=0,
    )


class TestCatalogShardRed(unittest.TestCase):
    def test_extreme_logits_remain_finite_without_overflow(self) -> None:
        loss_hi, err_hi = safe_pairwise_logistic(1200.0)
        loss_lo, err_lo = safe_pairwise_logistic(-1200.0)
        self.assertTrue(math.isfinite(loss_hi) and loss_hi == 0.0)
        self.assertEqual(err_hi, 0.0)
        self.assertTrue(math.isfinite(loss_lo) and loss_lo == 1200.0)
        self.assertEqual(err_lo, 1.0)

    def test_permutation_and_shard_split_invariance(self) -> None:
        pairs = [
            _norm_pair("P0", "shard-a", (0.5, -0.2, 0.9, 0.1, 0.3, -0.4), weight=1.1),
            _norm_pair("P1", "shard-b", (1.1, 0.4, -0.3, 0.6, -0.2, 0.8), weight=0.9),
            _norm_pair("P2", "shard-c", (-0.4, 0.7, 0.2, -0.5, 0.6, 0.1), weight=1.3),
            _norm_pair("P3", "shard-a", (0.8, 0.1, 0.4, 0.2, -0.1, 0.5), weight=0.7),
            _norm_pair("P4", "shard-b", (0.2, -0.6, 0.5, 0.3, 0.4, -0.2), weight=1.0),
        ]
        weights = (0.2, -0.15, 0.35, 0.1, 0.05, -0.1)
        cfg = ShardReductionConfig()
        ref = reduce_shard_pairwise(pairs, weights, cfg, shard_id="full")

        shuffled = list(pairs)
        random.Random(99).shuffle(shuffled)
        shuf_red = reduce_shard_pairwise(shuffled, weights, cfg, shard_id="shuf")
        for a, b in zip(ref.grad_sum, shuf_red.grad_sum):
            self.assertAlmostEqual(float(a), float(b), places=15)

        shards = partition_by_catalog_shard(shuffled)
        part_reds = [reduce_shard_pairwise(items, weights, cfg, shard_id=name) for name, items in shards.items()]
        merged = merge_shard_reductions(part_reds, policy_version="v1.0-baseline")
        for a, b in zip(ref.grad_sum, merged.grad_sum):
            self.assertAlmostEqual(float(a), float(b), places=15)
        self.assertAlmostEqual(float(ref.loss_sum), float(merged.loss_sum), places=15)

    def test_padding_pairs_skipped_in_reduction(self) -> None:
        pairs = [
            _norm_pair("P1", "shard-a", (0.5, 0.2, 0.3, 0.1, 0.4, 0.2), usable=True),
            _norm_pair("PAD", "shard-a", (9.9, 9.9, 9.9, 9.9, 9.9, 9.9), usable=False),
        ]
        cfg = ShardReductionConfig()
        red = reduce_shard_pairwise(pairs, (0.1,) * 6, cfg)
        self.assertEqual(red.valid_pairs, 1)
        self.assertEqual(red.padding_pairs, 1)

    def test_weight_overrides_zero_quarantined_pair(self) -> None:
        pairs = [
            _norm_pair("P1", "shard-a", (0.5, 0.2, 0.3, 0.1, 0.4, 0.2)),
            _norm_pair("P2", "shard-b", (2.0, -1.0, 3.0, 0.5, 0.1, 1.0)),
        ]
        cfg = ShardReductionConfig()
        red = reduce_shard_pairwise(pairs, (0.1,) * 6, cfg, weight_overrides={"P2": 0.0})
        self.assertEqual(red.valid_pairs, 1)
        self.assertEqual([d.pair_id for d in red.pair_diagnostics], ["P1"])

    def test_merge_rejects_mismatched_policy_or_frozen_shard(self) -> None:
        p = [_norm_pair("P1", "shard-a", (0.2,) * 6)]
        r1 = reduce_shard_pairwise(p, (0.1,) * 6, ShardReductionConfig(policy_version="v1.0-baseline"))
        with self.assertRaises(StalePolicyError):
            merge_shard_reductions([r1], policy_version="v2.0-new")

    def test_active_policy_frozen_blocks_reduction(self) -> None:
        frozen = PolicySnapshot("v1.0-baseline", revision=2, feature_dim=6, params={}, active=False, frozen=True)
        with self.assertRaises(StalePolicyError):
            reduce_shard_pairwise([_norm_pair("P1", "shard-a", (0.2,) * 6)], (0.1,) * 6, ShardReductionConfig(), active_policy=frozen)


if __name__ == "__main__":
    unittest.main()
