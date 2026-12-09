import tempfile
import unittest
from pathlib import Path

from servo_ratio_rank.reducer_ckpt_wal.contracts import (
    IdempotencyConflictError,
    OptimisticLockError,
    StalePolicyError,
)
from servo_ratio_rank.reducer_ckpt_wal.service import (
    ReducerWalLedger,
    compute_payload_digest,
)


class TestReducerCkptWal(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = ReducerWalLedger(":memory:", feature_dim=6)

    def tearDown(self) -> None:
        self.ledger.close()

    def test_bootstrap_creates_baseline_policy_and_checkpoint(self) -> None:
        policy = self.ledger.get_active_policy()
        ckpt = self.ledger.get_latest_checkpoint()
        self.assertEqual(policy.policy_version, "v1.0-baseline")
        self.assertEqual(policy.revision, 1)
        self.assertEqual(ckpt.step, 0)
        self.assertEqual(ckpt.weights, (0.0,) * 6)

    def test_idempotent_replay_returns_deduplicated_without_advancing_revision(self) -> None:
        digest = compute_payload_digest({"batch": "B-1", "n": 4})
        r1 = self.ledger.commit_batch(
            batch_id="B-1",
            policy_version="v1.0-baseline",
            payload_digest=digest,
            expected_revision=1,
            step=1,
            weights=(0.1,) * 6,
            moments={},
            pair_count=4,
            quarantined_count=0,
            parity_drift=0.0,
            decision="APPROVE",
            metrics={},
        )
        self.assertFalse(r1.deduplicated)
        self.assertEqual(r1.revision, 2)

        r2 = self.ledger.commit_batch(
            batch_id="B-1",
            policy_version="v1.0-baseline",
            payload_digest=digest,
            expected_revision=1,
            step=1,
            weights=(0.1,) * 6,
            moments={},
            pair_count=4,
            quarantined_count=0,
            parity_drift=0.0,
            decision="APPROVE",
            metrics={},
        )
        self.assertTrue(r2.deduplicated)
        self.assertEqual(r2.revision, 2)
        self.assertEqual(self.ledger.get_active_policy().revision, 2)

    def test_idempotency_conflict_raises_on_mismatched_digest(self) -> None:
        self.ledger.commit_batch(
            batch_id="B-DUP",
            policy_version="v1.0-baseline",
            payload_digest=compute_payload_digest({"v": 1}),
            expected_revision=1,
            step=1,
            weights=(0.1,) * 6,
            moments={},
            pair_count=4,
            quarantined_count=0,
            parity_drift=0.0,
            decision="APPROVE",
            metrics={},
        )
        with self.assertRaises(IdempotencyConflictError):
            self.ledger.commit_batch(
                batch_id="B-DUP",
                policy_version="v1.0-baseline",
                payload_digest=compute_payload_digest({"v": 2}),
                expected_revision=2,
                step=2,
                weights=(0.2,) * 6,
                moments={},
                pair_count=4,
                quarantined_count=0,
                parity_drift=0.0,
                decision="APPROVE",
                metrics={},
            )

    def test_optimistic_lock_rejects_stale_revision(self) -> None:
        with self.assertRaises(OptimisticLockError):
            self.ledger.activate_policy("v2.0", expected_revision=99)

    def test_rollback_freezes_superseded_batches_and_restores_checkpoint(self) -> None:
        self.ledger.commit_batch(
            batch_id="B-V1",
            policy_version="v1.0-baseline",
            payload_digest=compute_payload_digest({"v": 1}),
            expected_revision=1,
            step=1,
            weights=(0.25,) * 6,
            moments={},
            pair_count=10,
            quarantined_count=0,
            parity_drift=0.0,
            decision="APPROVE",
            metrics={},
        )
        self.ledger.activate_policy("v2.0-candidate", expected_revision=2)
        self.ledger.commit_batch(
            batch_id="B-V2",
            policy_version="v2.0-candidate",
            payload_digest=compute_payload_digest({"v": 2}),
            expected_revision=3,
            step=2,
            weights=(0.9,) * 6,
            moments={},
            pair_count=8,
            quarantined_count=0,
            parity_drift=0.0,
            decision="APPROVE",
            metrics={},
        )
        rb = self.ledger.rollback_policy("v1.0-baseline", expected_revision=4)
        self.assertEqual(rb.frozen_batches, 1)
        self.assertGreaterEqual(rb.frozen_checkpoints, 1)
        self.assertEqual(rb.restored_weights, (0.25,) * 6)
        with self.assertRaises(StalePolicyError):
            self.ledger.commit_batch(
                batch_id="B-V2-LATE",
                policy_version="v2.0-candidate",
                payload_digest=compute_payload_digest({"v": 3}),
                expected_revision=rb.new_revision,
                step=3,
                weights=(0.9,) * 6,
                moments={},
                pair_count=4,
                quarantined_count=0,
                parity_drift=0.0,
                decision="APPROVE",
                metrics={},
            )

    def test_late_batch_retraction_freezes_dependent_checkpoints(self) -> None:
        self.ledger.commit_batch(
            batch_id="B-1",
            policy_version="v1.0-baseline",
            payload_digest=compute_payload_digest({"b": 1}),
            expected_revision=1,
            step=1,
            weights=(0.1,) * 6,
            moments={},
            pair_count=5,
            quarantined_count=0,
            parity_drift=0.0,
            decision="APPROVE",
            metrics={},
        )
        self.ledger.commit_batch(
            batch_id="B-2",
            policy_version="v1.0-baseline",
            payload_digest=compute_payload_digest({"b": 2}),
            expected_revision=2,
            step=2,
            weights=(0.2,) * 6,
            moments={},
            pair_count=5,
            quarantined_count=0,
            parity_drift=0.0,
            decision="APPROVE",
            metrics={},
        )
        self.ledger.commit_batch(
            batch_id="B-3",
            policy_version="v1.0-baseline",
            payload_digest=compute_payload_digest({"b": 3}),
            expected_revision=3,
            step=3,
            weights=(0.3,) * 6,
            moments={},
            pair_count=5,
            quarantined_count=0,
            parity_drift=0.0,
            decision="APPROVE",
            metrics={},
        )
        ret = self.ledger.retract_late_batch("B-2", expected_revision=4)
        self.assertEqual(ret.frozen_batches, 1)
        self.assertEqual(ret.frozen_checkpoints, 2)
        self.assertEqual(ret.restored_step, 1)
        self.assertEqual(ret.restored_weights, (0.1,) * 6)
        audit = self.ledger.audit_snapshot()
        statuses = {b["batch_id"]: b["status"] for b in audit["batches"]}
        self.assertEqual(statuses["B-2"], "RETRACTED")
        self.assertEqual(statuses["B-3"], "FROZEN")
        self.assertEqual(statuses["B-1"], "COMMITTED")

    def test_file_backed_wal_persists_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "servo.sqlite3"
            store1 = ReducerWalLedger(db_path=db_path)
            store1.commit_batch(
                batch_id="B-DISK",
                policy_version="v1.0-baseline",
                payload_digest=compute_payload_digest({"d": 1}),
                expected_revision=1,
                step=1,
                weights=(0.4,) * 6,
                moments={},
                pair_count=6,
                quarantined_count=0,
                parity_drift=0.0,
                decision="APPROVE",
                metrics={},
            )
            store1.close()

            store2 = ReducerWalLedger(db_path=db_path)
            try:
                ckpt = store2.get_latest_checkpoint()
                self.assertEqual(ckpt.weights, (0.4,) * 6)
                self.assertEqual(ckpt.source_batch_id, "B-DISK")
            finally:
                store2.close()


if __name__ == "__main__":
    unittest.main()
