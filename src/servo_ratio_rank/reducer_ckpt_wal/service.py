"""SQLite WAL policy version ledger, checkpoints, idempotency, and rollbacks."""

import hashlib
import json
from pathlib import Path
import sqlite3
import time
from typing import Any

from servo_ratio_rank.reducer_ckpt_wal.contracts import (
    CheckpointRecord,
    IdempotencyConflictError,
    OptimisticLockError,
    PolicyLedgerError,
    PolicySnapshot,
    RetractionResult,
    RollbackResult,
    StalePolicyError,
    WalCommitReceipt,
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS ledger_meta (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    current_revision INTEGER NOT NULL,
    active_policy_version TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS policy_registry (
    policy_version TEXT PRIMARY KEY,
    revision INTEGER NOT NULL,
    feature_dim INTEGER NOT NULL,
    params_json TEXT NOT NULL,
    is_active INTEGER NOT NULL,
    is_frozen INTEGER NOT NULL DEFAULT 0,
    created_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS batch_commits (
    batch_id TEXT PRIMARY KEY,
    policy_version TEXT NOT NULL,
    payload_digest TEXT NOT NULL,
    revision INTEGER NOT NULL,
    status TEXT NOT NULL,
    pair_count INTEGER NOT NULL,
    quarantined_count INTEGER NOT NULL,
    parity_drift REAL NOT NULL,
    decision TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    created_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS rank_checkpoints (
    checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT,
    policy_version TEXT NOT NULL,
    revision INTEGER NOT NULL,
    step INTEGER NOT NULL,
    weights_json TEXT NOT NULL,
    moments_json TEXT NOT NULL,
    is_frozen INTEGER NOT NULL DEFAULT 0,
    source_batch_id TEXT NOT NULL,
    created_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    revision INTEGER NOT NULL,
    detail_json TEXT NOT NULL,
    created_ms INTEGER NOT NULL
);
"""


def compute_payload_digest(payload: Any) -> str:
    """Compute canonical SHA-256 hex digest for idempotent batch replay checks."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ReducerWalLedger:
    """Thread-safe SQLite WAL backing store for ranking policy versions and checkpoints."""

    def __init__(self, db_path: str | Path = ":memory:", feature_dim: int = 6, default_policy: str = "v1.0-baseline") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.feature_dim = feature_dim
        self.default_policy = default_policy
        self._conn = sqlite3.connect(self.db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        for pragma in ("journal_mode=WAL", "synchronous=NORMAL", "busy_timeout=5000", "foreign_keys=ON"):
            self._conn.execute(f"PRAGMA {pragma}")
        self._bootstrap()

    def _bootstrap(self) -> None:
        now_ms = int(time.time() * 1000)
        self._conn.executescript(SCHEMA_SQL)
        if self._conn.execute("SELECT 1 FROM ledger_meta WHERE id = 1").fetchone() is not None:
            return
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute("INSERT INTO ledger_meta (id, current_revision, active_policy_version) VALUES (1, 1, ?)", (self.default_policy,))
            self._conn.execute(
                "INSERT INTO policy_registry (policy_version, revision, feature_dim, params_json, is_active, is_frozen, created_ms) VALUES (?, 1, ?, '{}', 1, 0, ?)",
                (self.default_policy, self.feature_dim, now_ms),
            )
            self._insert_checkpoint(self.default_policy, 1, 0, [0.0] * self.feature_dim, {}, "BOOTSTRAP", now_ms)
            self._record_event("BOOTSTRAP", self.default_policy, 1, {"feature_dim": self.feature_dim}, now_ms)
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def _insert_checkpoint(
        self, policy_version: str, revision: int, step: int, weights: Any, moments: dict[str, Any], source_batch_id: str, now_ms: int
    ) -> int:
        cur = self._conn.execute(
            "INSERT INTO rank_checkpoints (policy_version, revision, step, weights_json, moments_json, is_frozen, source_batch_id, created_ms) VALUES (?, ?, ?, ?, ?, 0, ?, ?)",
            (policy_version, revision, step, json.dumps(list(weights)), json.dumps(moments, sort_keys=True), source_batch_id, now_ms),
        )
        return int(cur.lastrowid)

    def _record_event(self, event_type: str, policy_version: str, revision: int, detail: dict[str, Any], now_ms: int) -> None:
        self._conn.execute(
            "INSERT INTO audit_events (event_type, policy_version, revision, detail_json, created_ms) VALUES (?, ?, ?, ?, ?)",
            (event_type, policy_version, revision, json.dumps(detail, sort_keys=True), now_ms),
        )

    def close(self) -> None:
        """Close the SQLite connection."""
        self._conn.close()

    def _get_revision(self) -> int:
        return int(self._conn.execute("SELECT current_revision FROM ledger_meta WHERE id = 1").fetchone()["current_revision"])

    def _verify_expected_revision(self, expected_revision: int | None) -> int:
        current = self._get_revision()
        if expected_revision is not None and int(expected_revision) != current:
            raise OptimisticLockError(f"expected revision {expected_revision}, actual {current}")
        return current

    def get_active_policy(self) -> PolicySnapshot:
        """Return the currently active policy version snapshot."""
        row = self._conn.execute(
            "SELECT p.policy_version, m.current_revision, p.feature_dim, p.params_json, p.is_active, p.is_frozen "
            "FROM ledger_meta m JOIN policy_registry p ON p.policy_version = m.active_policy_version WHERE m.id = 1"
        ).fetchone()
        if row is None:
            raise PolicyLedgerError("active policy missing from ledger")
        return PolicySnapshot(
            policy_version=row["policy_version"], revision=int(row["current_revision"]),
            feature_dim=int(row["feature_dim"]), params=json.loads(row["params_json"]),
            active=bool(row["is_active"]), frozen=bool(row["is_frozen"]),
        )

    def get_latest_checkpoint(self, policy_version: str | None = None) -> CheckpointRecord:
        """Return the most recent non-frozen checkpoint for the specified or active policy."""
        target = policy_version or self.get_active_policy().policy_version
        row = self._conn.execute(
            "SELECT checkpoint_id, policy_version, revision, step, weights_json, moments_json, is_frozen, source_batch_id "
            "FROM rank_checkpoints WHERE policy_version = ? AND is_frozen = 0 ORDER BY checkpoint_id DESC LIMIT 1",
            (target,),
        ).fetchone()
        if row is None:
            raise PolicyLedgerError(f"no unfrozen checkpoint found for policy {target}")
        return CheckpointRecord(
            checkpoint_id=int(row["checkpoint_id"]), policy_version=row["policy_version"], revision=int(row["revision"]),
            step=int(row["step"]), weights=tuple(float(v) for v in json.loads(row["weights_json"])),
            moments=json.loads(row["moments_json"]), frozen=bool(row["is_frozen"]), source_batch_id=row["source_batch_id"],
        )

    def activate_policy(self, policy_version: str, expected_revision: int | None = None, params: dict[str, Any] | None = None) -> PolicySnapshot:
        """Register or switch to a policy version under optimistic revision locking."""
        clean_ver = policy_version.strip()
        if not clean_ver:
            raise ValueError("policy_version cannot be empty")
        now_ms = int(time.time() * 1000)
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            new_rev = self._verify_expected_revision(expected_revision) + 1
            prev_ckpt = self.get_latest_checkpoint()
            self._conn.execute("UPDATE policy_registry SET is_active = 0")
            params_obj = params or {}
            params_json = json.dumps(params_obj, sort_keys=True)
            if self._conn.execute("SELECT 1 FROM policy_registry WHERE policy_version = ?", (clean_ver,)).fetchone() is None:
                self._conn.execute(
                    "INSERT INTO policy_registry (policy_version, revision, feature_dim, params_json, is_active, is_frozen, created_ms) VALUES (?, ?, ?, ?, 1, 0, ?)",
                    (clean_ver, new_rev, self.feature_dim, params_json, now_ms),
                )
                self._insert_checkpoint(clean_ver, new_rev, prev_ckpt.step, prev_ckpt.weights, prev_ckpt.moments, "POLICY_ACTIVATE", now_ms)
            else:
                self._conn.execute(
                    "UPDATE policy_registry SET revision = ?, params_json = ?, is_active = 1, is_frozen = 0 WHERE policy_version = ?",
                    (new_rev, params_json, clean_ver),
                )
            self._conn.execute("UPDATE ledger_meta SET current_revision = ?, active_policy_version = ? WHERE id = 1", (new_rev, clean_ver))
            self._record_event("ACTIVATE_POLICY", clean_ver, new_rev, params_obj, now_ms)
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise
        return self.get_active_policy()

    def commit_batch(
        self, batch_id: str, policy_version: str, payload_digest: str, expected_revision: int | None,
        step: int, weights: tuple[float, ...], moments: dict[str, Any], pair_count: int,
        quarantined_count: int, parity_drift: float, decision: str, metrics: dict[str, Any],
    ) -> WalCommitReceipt:
        """Idempotently commit a ranking batch and persist its checkpoint."""
        now_ms = int(time.time() * 1000)
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            existing = self._conn.execute(
                "SELECT batch_id, policy_version, payload_digest, revision, status FROM batch_commits WHERE batch_id = ?", (batch_id,)
            ).fetchone()
            if existing is not None:
                if existing["payload_digest"] != payload_digest:
                    raise IdempotencyConflictError(f"batch_id {batch_id} payload digest mismatch")
                ckpt_row = self._conn.execute(
                    "SELECT checkpoint_id FROM rank_checkpoints WHERE source_batch_id = ? ORDER BY checkpoint_id DESC LIMIT 1", (batch_id,)
                ).fetchone()
                self._conn.execute("COMMIT")
                return WalCommitReceipt(
                    batch_id=batch_id, policy_version=existing["policy_version"], revision=int(existing["revision"]),
                    checkpoint_id=int(ckpt_row["checkpoint_id"]) if ckpt_row else 0, deduplicated=True, status=existing["status"],
                )

            new_rev = self._verify_expected_revision(expected_revision) + 1
            policy_row = self._conn.execute("SELECT is_active, is_frozen FROM policy_registry WHERE policy_version = ?", (policy_version,)).fetchone()
            active_ver = self._conn.execute("SELECT active_policy_version FROM ledger_meta WHERE id = 1").fetchone()["active_policy_version"]
            if policy_row is None or not policy_row["is_active"] or policy_row["is_frozen"] or active_ver != policy_version:
                raise StalePolicyError(f"policy {policy_version} is inactive or frozen")

            self._conn.execute(
                "INSERT INTO batch_commits (batch_id, policy_version, payload_digest, revision, status, pair_count, quarantined_count, parity_drift, decision, metrics_json, created_ms) "
                "VALUES (?, ?, ?, ?, 'COMMITTED', ?, ?, ?, ?, ?, ?)",
                (batch_id, policy_version, payload_digest, new_rev, pair_count, quarantined_count, parity_drift, decision, json.dumps(metrics, sort_keys=True), now_ms),
            )
            ckpt_id = self._insert_checkpoint(policy_version, new_rev, step, weights, moments, batch_id, now_ms)
            self._conn.execute("UPDATE ledger_meta SET current_revision = ? WHERE id = 1", (new_rev,))
            self._record_event("BATCH_COMMIT", policy_version, new_rev, {"batch_id": batch_id, "decision": decision}, now_ms)
            self._conn.execute("COMMIT")
            return WalCommitReceipt(batch_id=batch_id, policy_version=policy_version, revision=new_rev, checkpoint_id=ckpt_id, deduplicated=False, status="COMMITTED")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def rollback_policy(self, target_version: str, expected_revision: int | None = None, reason: str = "manual_rollback") -> RollbackResult:
        """Roll back active ranking policy, freezing superseded batches and checkpoints."""
        now_ms = int(time.time() * 1000)
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            new_rev = self._verify_expected_revision(expected_revision) + 1
            if self._conn.execute("SELECT 1 FROM policy_registry WHERE policy_version = ?", (target_version,)).fetchone() is None:
                raise StalePolicyError(f"unknown rollback target policy {target_version}")
            ckpt_row = self._conn.execute(
                "SELECT step, weights_json FROM rank_checkpoints WHERE policy_version = ? AND is_frozen = 0 ORDER BY checkpoint_id DESC LIMIT 1",
                (target_version,),
            ).fetchone()
            if ckpt_row is None:
                raise PolicyLedgerError(f"no clean checkpoint available for {target_version}")

            cur_b = self._conn.execute("UPDATE batch_commits SET status = 'FROZEN' WHERE policy_version != ? AND status = 'COMMITTED'", (target_version,))
            cur_c = self._conn.execute("UPDATE rank_checkpoints SET is_frozen = 1 WHERE policy_version != ? AND is_frozen = 0", (target_version,))
            self._conn.execute("UPDATE policy_registry SET is_active = 0, is_frozen = 1 WHERE policy_version != ?", (target_version,))
            self._conn.execute("UPDATE policy_registry SET is_active = 1, is_frozen = 0, revision = ? WHERE policy_version = ?", (new_rev, target_version))
            self._conn.execute("UPDATE ledger_meta SET current_revision = ?, active_policy_version = ? WHERE id = 1", (new_rev, target_version))
            self._record_event("POLICY_ROLLBACK", target_version, new_rev, {"reason": reason, "frozen_batches": cur_b.rowcount}, now_ms)
            self._conn.execute("COMMIT")
            return RollbackResult(
                target_version=target_version, new_revision=new_rev, restored_step=int(ckpt_row["step"]),
                restored_weights=tuple(float(v) for v in json.loads(ckpt_row["weights_json"])),
                frozen_batches=int(cur_b.rowcount), frozen_checkpoints=int(cur_c.rowcount),
            )
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def retract_late_batch(self, batch_id: str, expected_revision: int | None = None, reason: str = "late_batch_retraction") -> RetractionResult:
        """Retract a committed batch and cascade-freeze all subsequent commits/checkpoints."""
        now_ms = int(time.time() * 1000)
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            new_rev = self._verify_expected_revision(expected_revision) + 1
            target = self._conn.execute("SELECT policy_version, revision FROM batch_commits WHERE batch_id = ?", (batch_id,)).fetchone()
            if target is None:
                raise PolicyLedgerError(f"unknown batch_id {batch_id}")

            cutoff_rev, policy_ver = int(target["revision"]), target["policy_version"]
            self._conn.execute("UPDATE batch_commits SET status = 'RETRACTED' WHERE batch_id = ?", (batch_id,))
            cur_b = self._conn.execute("UPDATE batch_commits SET status = 'FROZEN' WHERE revision > ? AND status = 'COMMITTED'", (cutoff_rev,))
            cur_c = self._conn.execute("UPDATE rank_checkpoints SET is_frozen = 1 WHERE revision >= ? AND is_frozen = 0", (cutoff_rev,))
            prior_ckpt = self._conn.execute(
                "SELECT step, weights_json FROM rank_checkpoints WHERE policy_version = ? AND is_frozen = 0 AND revision < ? ORDER BY checkpoint_id DESC LIMIT 1",
                (policy_ver, cutoff_rev),
            ).fetchone()
            restored_step = int(prior_ckpt["step"]) if prior_ckpt else 0
            restored_weights = tuple(float(v) for v in json.loads(prior_ckpt["weights_json"])) if prior_ckpt else (0.0,) * self.feature_dim

            self._conn.execute("UPDATE ledger_meta SET current_revision = ? WHERE id = 1", (new_rev,))
            self._record_event("BATCH_RETRACTED", policy_ver, new_rev, {"batch_id": batch_id, "reason": reason}, now_ms)
            self._conn.execute("COMMIT")
            return RetractionResult(
                batch_id=batch_id, new_revision=new_rev, frozen_batches=int(cur_b.rowcount),
                frozen_checkpoints=int(cur_c.rowcount), restored_step=restored_step, restored_weights=restored_weights,
            )
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def audit_snapshot(self, limit: int = 50) -> dict[str, Any]:
        """Return recent batch commits, checkpoints, and policy audit events."""
        batches = [dict(r) for r in self._conn.execute("SELECT batch_id, policy_version, revision, status, pair_count, quarantined_count, parity_drift, decision, created_ms FROM batch_commits ORDER BY revision DESC LIMIT ?", (limit,)).fetchall()]
        checkpoints = [dict(r) for r in self._conn.execute("SELECT checkpoint_id, policy_version, revision, step, is_frozen, source_batch_id FROM rank_checkpoints ORDER BY checkpoint_id DESC LIMIT ?", (limit,)).fetchall()]
        events = [dict(r) for r in self._conn.execute("SELECT event_id, event_type, policy_version, revision, detail_json, created_ms FROM audit_events ORDER BY event_id DESC LIMIT ?", (limit,)).fetchall()]
        return {"active_policy": self.get_active_policy().policy_version, "current_revision": self._get_revision(), "batches": batches, "checkpoints": checkpoints, "events": events}
