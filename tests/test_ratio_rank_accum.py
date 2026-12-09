from decimal import Decimal
import unittest

from servo_ratio_rank.backlash_pad_norm.contracts import NormalizedGearPair
from servo_ratio_rank.catalog_shard_red.contracts import ShardReductionConfig, ShardReductionSummary
from servo_ratio_rank.catalog_shard_red.service import reduce_shard_pairwise
from servo_ratio_rank.ratio_rank_accum.contracts import RankAccumConfig
from servo_ratio_rank.ratio_rank_accum.service import (
    accumulate_reduction,
    apply_accumulated_step,
    compute_effective_lr,
    create_accum_state,
    freeze_accum_state,
)
from servo_ratio_rank.reducer_ckpt_wal.contracts import StalePolicyError


def _make_norm(pid: str, delta: tuple[float, ...], usable: bool = True) -> NormalizedGearPair:
    return NormalizedGearPair(
        pair_id=pid,
        query_id=f"Q-{pid}",
        pos_sku=f"PGX-{pid}",
        neg_sku=f"PLE-{pid}",
        catalog_shard="shard-helical",
        policy_version="v1.0-baseline",
        pos_norm=delta,
        neg_norm=(0.0,) * 6,
        delta_norm=delta,
        pad_mask=1.0 if usable else 0.0,
        pair_weight=1.0 if usable else 0.0,
        gear_ratio=16.0,
        nominal_torque_nm=250.0,
        nominal_backlash_arcmin=2.5,
        usable=usable,
        isolated_coords=0,
    )


class TestRatioRankAccum(unittest.TestCase):
    def test_micro_batch_matches_full_batch_gradient_update(self) -> None:
        pairs = [
            _make_norm("P1", (0.6, -0.3, 0.8, 0.2, 0.1, -0.5)),
            _make_norm("P2", (-0.2, 0.7, 0.4, -0.3, 0.5, 0.2)),
            _make_norm("P3", (0.9, 0.1, -0.4, 0.6, -0.2, 0.7)),
            _make_norm("P4", (0.3, 0.4, 0.2, 0.1, 0.3, 0.1)),
        ]
        init_w = (0.1, -0.1, 0.2, 0.0, 0.05, -0.05)
        red_cfg = ShardReductionConfig()
        acc_cfg = RankAccumConfig()

        full_red = reduce_shard_pairwise(pairs, init_w, red_cfg, shard_id="full")
        st_full = accumulate_reduction(create_accum_state(init_w), full_red)
        next_full, rep_full = apply_accumulated_step(st_full, acc_cfg)

        st_micro = create_accum_state(init_w)
        for chunk in (pairs[:2], pairs[2:]):
            r = reduce_shard_pairwise(chunk, init_w, red_cfg, shard_id="micro")
            st_micro = accumulate_reduction(st_micro, r)
        next_micro, rep_micro = apply_accumulated_step(st_micro, acc_cfg)

        for a, b in zip(next_full.weights, next_micro.weights):
            self.assertAlmostEqual(a, b, places=14)
        self.assertAlmostEqual(rep_full.mean_loss, rep_micro.mean_loss, places=14)

    def test_all_padding_batch_produces_zero_update(self) -> None:
        init_w = (0.2, -0.1, 0.3, 0.0, 0.1, -0.2)
        pad_red = reduce_shard_pairwise([_make_norm("PAD", (0.0,) * 6, usable=False)], init_w, ShardReductionConfig())
        st = accumulate_reduction(create_accum_state(init_w), pad_red)
        next_st, rep = apply_accumulated_step(st, RankAccumConfig())
        self.assertTrue(rep.skipped)
        self.assertEqual(rep.delta_norm, 0.0)
        self.assertEqual(next_st.step, 0)
        self.assertEqual(next_st.weights, init_w)

    def test_l2_norm_clipping_bounds_large_gradients(self) -> None:
        init_w = (0.0,) * 6
        big_red = ShardReductionSummary(
            shard_id="big",
            policy_version="v1.0-baseline",
            grad_sum=(Decimal("100.0"),) * 6,
            loss_sum=Decimal("50.0"),
            weight_sum=Decimal("1.0"),
            valid_pairs=1,
            padding_pairs=0,
            pair_diagnostics=(),
        )
        cfg = RankAccumConfig(base_lr=0.1, clip_norm=2.0, l2_reg=0.0)
        st = accumulate_reduction(create_accum_state(init_w), big_red)
        next_st, rep = apply_accumulated_step(st, cfg)
        self.assertTrue(rep.clipped)
        self.assertAlmostEqual(rep.delta_norm, 0.2, places=10)
        self.assertLess(abs(next_st.weights[0]), 0.1)

    def test_versioned_decay_schedule_respects_floor(self) -> None:
        cfg = RankAccumConfig(base_lr=0.1, decay_rate=0.5, min_lr=0.01)
        self.assertAlmostEqual(compute_effective_lr(cfg, 0), 0.1)
        self.assertAlmostEqual(compute_effective_lr(cfg, 1), 0.05)
        self.assertAlmostEqual(compute_effective_lr(cfg, 10), 0.01)

    def test_frozen_accumulator_rejects_accumulation_and_step(self) -> None:
        st = freeze_accum_state(create_accum_state((0.1,) * 6))
        red = reduce_shard_pairwise([_make_norm("P1", (0.5,) * 6)], (0.1,) * 6, ShardReductionConfig())
        with self.assertRaises(StalePolicyError):
            accumulate_reduction(st, red)
        with self.assertRaises(StalePolicyError):
            apply_accumulated_step(st, RankAccumConfig())

    def test_policy_version_mismatch_blocked_in_accumulator(self) -> None:
        st = create_accum_state((0.1,) * 6, policy_version="v1.0-baseline")
        red = reduce_shard_pairwise(
            [_make_norm("P1", (0.5,) * 6)],
            (0.1,) * 6,
            ShardReductionConfig(),
        )
        with self.assertRaises(StalePolicyError):
            apply_accumulated_step(
                accumulate_reduction(st, red),
                RankAccumConfig(policy_version="v2.0-new"),
            )


if __name__ == "__main__":
    unittest.main()
