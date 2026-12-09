from decimal import Decimal
import unittest

from servo_ratio_rank.catalog_shard_red.contracts import (
    PairwiseSampleDiag,
    ShardReductionSummary,
)
from servo_ratio_rank.ratio_rank_accum.contracts import RankStepReport
from servo_ratio_rank.reducer_ckpt_wal.contracts import PolicySnapshot, StalePolicyError
from servo_ratio_rank.torque_drift_gate.contracts import DriftGatePolicy
from servo_ratio_rank.torque_drift_gate.service import evaluate_torque_drift_gate


def _diag(
    pair_id: str,
    shard: str,
    loss: float,
    ratio: float = 16.0,
    torque_nm: float = 320.0,
    backlash: float = 3.0,
) -> PairwiseSampleDiag:
    return PairwiseSampleDiag(
        pair_id=pair_id,
        catalog_shard=shard,
        logit=0.2,
        loss=loss,
        residual_prob=0.45,
        gear_ratio=ratio,
        nominal_torque_nm=torque_nm,
        nominal_backlash_arcmin=backlash,
        effective_weight=1.0,
    )


def _summary(diags: list[PairwiseSampleDiag], version: str = "v1.0-baseline", frozen: bool = False) -> ShardReductionSummary:
    return ShardReductionSummary(
        shard_id="merged",
        policy_version=version,
        grad_sum=(Decimal("0.1"),) * 6,
        loss_sum=Decimal(str(sum(d.loss for d in diags))),
        weight_sum=Decimal(str(len(diags))),
        valid_pairs=len(diags),
        padding_pairs=0,
        pair_diagnostics=tuple(diags),
        frozen=frozen,
    )


def _step_report(version: str = "v1.0-baseline") -> RankStepReport:
    return RankStepReport(
        policy_version=version,
        step_before=0,
        step_after=1,
        learning_rate=0.06,
        grad_l2_norm=0.5,
        clipped=False,
        mean_loss=0.6,
        valid_pairs=4,
        skipped=False,
        delta_norm=0.03,
    )


class TestTorqueDriftGate(unittest.TestCase):
    def test_clean_batch_approved_with_zero_quarantine(self) -> None:
        diags = [_diag(f"P{i}", "shard-helical", 0.55 + i * 0.02) for i in range(6)]
        res = evaluate_torque_drift_gate(_summary(diags), _step_report(), 1e-12, DriftGatePolicy())
        self.assertTrue(res.approved)
        self.assertEqual(res.decision, "APPROVE")
        self.assertEqual(res.quarantined_pairs, ())

    def test_torque_spike_quarantined_while_high_ratio_tail_preserved(self) -> None:
        diags = [_diag(f"N{i}", "shard-helical", 0.55) for i in range(8)]
        diags.append(_diag("SPIKE-TORQUE", "shard-bad", 0.70, ratio=10.0, torque_nm=8200.0, backlash=4.0))
        diags.append(_diag("TAIL-100", "shard-robotic", 1.80, ratio=100.0, torque_nm=4100.0, backlash=2.0))
        res = evaluate_torque_drift_gate(_summary(diags), _step_report(), 0.0, DriftGatePolicy())
        self.assertTrue(res.approved)
        self.assertIn("SPIKE-TORQUE", res.quarantined_pairs)
        self.assertIn("shard-bad", res.quarantined_shards)
        self.assertEqual(res.weight_overrides["SPIKE-TORQUE"], 0.0)
        self.assertNotIn("TAIL-100", res.quarantined_pairs)
        self.assertIn("TAIL-100", res.downweighted_tail_pairs)
        self.assertGreater(res.weight_overrides["TAIL-100"], 0.0)

    def test_excessive_parity_drift_rejects_release(self) -> None:
        diags = [_diag(f"P{i}", "shard-helical", 0.5) for i in range(4)]
        res = evaluate_torque_drift_gate(
            _summary(diags),
            _step_report(),
            parity_drift=1e-4,
            policy=DriftGatePolicy(max_parity_drift=1e-8),
        )
        self.assertFalse(res.approved)
        self.assertEqual(res.decision, "REJECT_DRIFT")

    def test_excessive_quarantine_ratio_holds_release(self) -> None:
        diags = [
            _diag("BAD-1", "shard-bad", 0.9, ratio=8.0, backlash=80.0),
            _diag("BAD-2", "shard-bad", 0.9, ratio=8.0, backlash=90.0),
            _diag("OK-1", "shard-helical", 0.5, ratio=10.0, backlash=2.0),
        ]
        res = evaluate_torque_drift_gate(_summary(diags), _step_report(), 0.0, DriftGatePolicy(max_quarantine_ratio=0.35))
        self.assertFalse(res.approved)
        self.assertEqual(res.decision, "HOLD_QUARANTINE")

    def test_stale_policy_version_freezes_commit(self) -> None:
        diags = [_diag("P1", "shard-helical", 0.5)]
        active = PolicySnapshot("v2.0-new", revision=3, feature_dim=6, params={}, active=True, frozen=False)
        with self.assertRaises(StalePolicyError):
            evaluate_torque_drift_gate(
                _summary(diags, version="v1.0-baseline"),
                _step_report("v1.0-baseline"),
                0.0,
                DriftGatePolicy(policy_version="v1.0-baseline"),
                active_policy=active,
            )

    def test_negative_or_non_finite_parity_drift_rejected(self) -> None:
        diags = [_diag("P1", "shard-helical", 0.5)]
        with self.assertRaises(ValueError):
            evaluate_torque_drift_gate(_summary(diags), _step_report(), -0.1, DriftGatePolicy())


if __name__ == "__main__":
    unittest.main()
