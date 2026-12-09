import math
import unittest

from servo_ratio_rank.backlash_pad_norm.contracts import NormPolicyConfig
from servo_ratio_rank.backlash_pad_norm.service import (
    compute_shard_moments,
    merge_channel_moments,
    normalize_gear_pairs,
)
from servo_ratio_rank.gear_query_batch.contracts import FEATURE_DIM, GearCandidatePair
from servo_ratio_rank.gear_query_batch.service import make_padding_pair
from servo_ratio_rank.reducer_ckpt_wal.contracts import PolicySnapshot, StalePolicyError


def _make_pair(
    pair_id: str,
    pos: tuple[float, ...],
    neg: tuple[float, ...],
    shard: str = "shard-a",
    policy: str = "v1.0-baseline",
) -> GearCandidatePair:
    return GearCandidatePair(
        pair_id=pair_id,
        query_id="Q-1",
        pos_sku=f"POS-{pair_id}",
        neg_sku=f"NEG-{pair_id}",
        catalog_shard=shard,
        timestamp_ms=10_000,
        policy_version=policy,
        pos_features=pos,
        neg_features=neg,
    )


class TestBacklashPadNorm(unittest.TestCase):
    def test_shifted_moments_resist_large_offset_cancellation(self) -> None:
        offset = 1e8
        base_pairs = [
            _make_pair("P1", (1.1, 2.2, 3.3, 4.4, 0.9, 10.0), (0.8, 1.9, 2.8, 4.1, 0.85, 8.0)),
            _make_pair("P2", (1.6, 2.7, 3.8, 4.9, 0.96, 14.0), (1.0, 2.1, 3.0, 4.2, 0.88, 9.0)),
            _make_pair("P3", (1.9, 3.0, 4.1, 5.2, 0.98, 18.0), (1.2, 2.3, 3.2, 4.5, 0.91, 11.0)),
        ]
        shifted_pairs = [
            _make_pair(
                p.pair_id,
                tuple(v + offset for v in p.pos_features),
                tuple(v + offset for v in p.neg_features),
            )
            for p in base_pairs
        ]
        cfg = NormPolicyConfig(max_abs_feature=1e13)
        norm_base, _ = normalize_gear_pairs(base_pairs, cfg)
        norm_shift, _ = normalize_gear_pairs(shifted_pairs, cfg)
        max_diff = max(
            abs(a.delta_norm[k] - b.delta_norm[k])
            for a, b in zip(norm_base, norm_shift)
            for k in range(FEATURE_DIM)
        )
        self.assertLess(max_diff, 1e-6)

    def test_zero_variance_channel_uses_min_scale_floor(self) -> None:
        pairs = [
            _make_pair("P1", (5.0, 1.0, 2.0, 3.0, 4.0, 5.0), (5.0, 0.5, 1.5, 2.5, 3.5, 4.5)),
            _make_pair("P2", (5.0, 2.0, 3.0, 4.0, 5.0, 6.0), (5.0, 1.5, 2.5, 3.5, 4.5, 5.5)),
        ]
        cfg = NormPolicyConfig(min_scale_floor=1e-6)
        normed, stats = normalize_gear_pairs(pairs, cfg)
        self.assertIn(0, stats.zero_variance_channels)
        self.assertEqual(float(stats.scales[0]), 1e-6)
        self.assertEqual(normed[0].delta_norm[0], 0.0)

    def test_missing_spec_sentinels_and_non_finite_isolated(self) -> None:
        pairs = [
            _make_pair("P1", (1.0, 2.0, 3.0, 4.0, 0.95, 20.0), (0.5, 1.5, 2.5, 3.5, 0.90, 15.0)),
            _make_pair("P2", (1.5, -9999.0, math.nan, 4.5, 0.97, 25.0), (0.8, 1.7, 2.7, math.inf, 0.91, 18.0)),
        ]
        cfg = NormPolicyConfig()
        normed, stats = normalize_gear_pairs(pairs, cfg)
        self.assertEqual(stats.isolated_sentinel_coords, 3)
        self.assertEqual(normed[1].delta_norm[1], 0.0)
        self.assertEqual(normed[1].delta_norm[2], 0.0)
        self.assertEqual(normed[1].delta_norm[3], 0.0)
        self.assertTrue(all(math.isfinite(v) for v in normed[1].delta_norm))

    def test_padding_slots_receive_zero_mask_and_do_not_shift_stats(self) -> None:
        real = [
            _make_pair("P1", (1.2, 2.0, 3.0, 4.0, 0.95, 22.0), (0.8, 1.4, 2.2, 3.4, 0.90, 16.0)),
            _make_pair("P2", (1.8, 2.8, 3.6, 4.6, 0.97, 28.0), (1.1, 1.9, 2.7, 3.8, 0.92, 19.0)),
        ]
        padded = real + [make_padding_pair(0, "v1.0-baseline", 10_000), make_padding_pair(1, "v1.0-baseline", 10_000)]
        cfg = NormPolicyConfig()
        norm_real, st_real = normalize_gear_pairs(real, cfg)
        norm_pad, st_pad = normalize_gear_pairs(padded, cfg)
        self.assertEqual(st_real.means, st_pad.means)
        self.assertEqual(st_real.scales, st_pad.scales)
        self.assertEqual(st_pad.padding_pair_count, 2)
        self.assertEqual(norm_pad[2].pad_mask, 0.0)
        self.assertFalse(norm_pad[2].usable)
        self.assertEqual(norm_pad[2].delta_norm, (0.0,) * FEATURE_DIM)
        self.assertEqual(norm_real[0].delta_norm, norm_pad[0].delta_norm)

    def test_shard_moment_merge_matches_full_batch_moments(self) -> None:
        pairs = [
            _make_pair("P1", (1.0, 2.0, 3.0, 4.0, 0.9, 10.0), (0.7, 1.5, 2.5, 3.5, 0.85, 8.0), shard="s1"),
            _make_pair("P2", (1.5, 2.5, 3.5, 4.5, 0.95, 14.0), (0.9, 1.8, 2.9, 3.9, 0.89, 10.0), shard="s2"),
            _make_pair("P3", (2.0, 3.0, 4.0, 5.0, 0.98, 18.0), (1.2, 2.2, 3.1, 4.1, 0.92, 12.0), shard="s1"),
        ]
        cfg = NormPolicyConfig()
        full_m = compute_shard_moments(pairs, cfg)
        m1 = compute_shard_moments([pairs[0], pairs[2]], cfg)
        m2 = compute_shard_moments([pairs[1]], cfg)
        merged_m = merge_channel_moments([m2, m1])
        for a, b in zip(full_m, merged_m):
            self.assertEqual(a.count, b.count)
            self.assertAlmostEqual(float(a.mean), float(b.mean), places=12)
            self.assertAlmostEqual(float(a.m2), float(b.m2), places=12)

    def test_stale_or_frozen_policy_raises_error(self) -> None:
        pairs = [_make_pair("P1", (1.0,) * 6, (0.5,) * 6, policy="v1.0-baseline")]
        frozen = PolicySnapshot("v1.0-baseline", revision=2, feature_dim=6, params={}, active=True, frozen=True)
        with self.assertRaises(StalePolicyError):
            normalize_gear_pairs(pairs, NormPolicyConfig(), active_policy=frozen)


if __name__ == "__main__":
    unittest.main()
