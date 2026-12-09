"""Contracts and exceptions for the SQLite WAL ranking policy ledger."""

from dataclasses import dataclass
from typing import Any


class PolicyLedgerError(RuntimeError):
    """Base error raised by the WAL policy and checkpoint ledger."""


class OptimisticLockError(PolicyLedgerError):
    """Raised when expected_revision does not match the current ledger revision."""


class IdempotencyConflictError(PolicyLedgerError):
    """Raised when a batch_id is reused with a different payload digest."""


class StalePolicyError(PolicyLedgerError):
    """Raised when an operation references an inactive, unknown, or frozen policy."""


@dataclass(frozen=True)
class PolicySnapshot:
    """Authoritative ranking policy version state passed downstream."""

    policy_version: str
    revision: int
    feature_dim: int
    params: dict[str, Any]
    active: bool
    frozen: bool


@dataclass(frozen=True)
class CheckpointRecord:
    """Persisted weight and moment checkpoint linked to a policy revision."""

    checkpoint_id: int
    policy_version: str
    revision: int
    step: int
    weights: tuple[float, ...]
    moments: dict[str, Any]
    frozen: bool
    source_batch_id: str


@dataclass(frozen=True)
class WalCommitReceipt:
    """Outcome of a batch commit transaction."""

    batch_id: str
    policy_version: str
    revision: int
    checkpoint_id: int
    deduplicated: bool
    status: str


@dataclass(frozen=True)
class RollbackResult:
    """Summary of a policy rollback and frozen downstream artifacts."""

    target_version: str
    new_revision: int
    restored_step: int
    restored_weights: tuple[float, ...]
    frozen_batches: int
    frozen_checkpoints: int


@dataclass(frozen=True)
class RetractionResult:
    """Summary of a late batch retraction and cascade freeze."""

    batch_id: str
    new_revision: int
    frozen_batches: int
    frozen_checkpoints: int
    restored_step: int
    restored_weights: tuple[float, ...]
