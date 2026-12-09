"""Data contracts for servo gearbox query candidate-pair batches."""

from dataclasses import dataclass

FEATURE_DIM = 6


@dataclass(frozen=True)
class GearCandidatePair:
    """Single pairwise ranking observation comparing preferred vs baseline gearbox SKU."""

    pair_id: str
    query_id: str
    pos_sku: str
    neg_sku: str
    catalog_shard: str
    timestamp_ms: int
    policy_version: str
    pos_features: tuple[float, ...]
    neg_features: tuple[float, ...]
    gear_ratio: float = 10.0
    nominal_torque_nm: float = 120.0
    nominal_backlash_arcmin: float = 3.0
    pair_weight: float = 1.0
    is_padding: bool = False

    def canonical_key(self) -> tuple[str, str, str, str]:
        """Return deterministic ordering key independent of arrival order."""
        return (self.query_id, self.pos_sku, self.neg_sku, self.pair_id)


@dataclass(frozen=True)
class WindowGateConfig:
    """Timestamp window gate parameters for query candidate pairs."""

    window_start_ms: int
    window_end_ms: int
    late_grace_ms: int = 2500
    max_batch_size: int = 512

    def __post_init__(self) -> None:
        if self.window_end_ms < self.window_start_ms:
            raise ValueError("window_end_ms must be >= window_start_ms")
        if self.late_grace_ms < 0:
            raise ValueError("late_grace_ms must be >= 0")
        if self.max_batch_size <= 0:
            raise ValueError("max_batch_size must be > 0")


@dataclass(frozen=True)
class MicroBatchSlice:
    """Fixed or variable micro-batch slice of candidate pairs."""

    slice_index: int
    pairs: tuple[GearCandidatePair, ...]
    valid_count: int
    padding_count: int


@dataclass(frozen=True)
class BatchIngestionReport:
    """Summary of window gating and micro-batch slicing."""

    accepted_pairs: tuple[GearCandidatePair, ...]
    slices: tuple[MicroBatchSlice, ...]
    total_received: int
    accepted_count: int
    rejected_future: int
    rejected_expired: int
    rejected_invalid: int
    padding_slots_added: int
