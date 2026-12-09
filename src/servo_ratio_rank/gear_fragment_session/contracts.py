"""Contracts for order-invariant fragmented sample-set reassembly.

A logical paired-selection sample set (one *selection batch*) may arrive as
several *fragments* over a flaky link.  Each fragment occupies a deterministic
slot in a plan; slots may arrive out of order, be empty, carry padding slots,
or contain samples outside the timestamp window.  The session store deduplicates
resends by fragment identity/content, assembles the canonical slot-ordered set,
and lets the coordinator decide when a provisional refresh is safe versus when
the complete set may be committed through the unchanged whole-batch pipeline.
"""

from dataclasses import asdict, dataclass, field
from typing import Any

from servo_ratio_rank.gear_query_batch.contracts import GearCandidatePair
from servo_ratio_rank.reducer_ckpt_wal.contracts import IdempotencyConflictError, StalePolicyError

# Session lifecycle states.
SESSION_OPEN = "OPEN"                # plan created, no fragment yet (or still open-ended)
SESSION_COLLECTING = "COLLECTING"    # at least one slot received, plan incomplete
SESSION_READY = "READY"              # every planned slot received, awaiting commit
SESSION_COMMITTED = "COMMITTED"      # assembled set committed via the ranking WAL pipeline
SESSION_INVALIDATED = "INVALIDATED"  # policy rollback superseded the outstanding session

# System refresh decisions returned to callers; the client never forces a refresh.
ACTION_WAIT = "WAIT"        # coverage below the safety gate: keep the last stable ranking
ACTION_PREVIEW = "PREVIEW"   # partial set is safe for a read-only provisional ranking
ACTION_COMMIT = "COMMIT"    # all slots collected: assemble and commit the canonical batch


class FragmentSessionError(RuntimeError):
    """Base class for fragment session assembly errors."""


class FragmentSessionNotFoundError(FragmentSessionError):
    """Raised when a referenced fragment session does not exist."""


class FragmentSlotConflictError(IdempotencyConflictError, FragmentSessionError):
    """Raised when a fragment slot/id is resent with inconsistent content."""


class FragmentSessionInvalidatedError(StalePolicyError, FragmentSessionError):
    """Raised when an outstanding session was invalidated by a policy rollback."""


@dataclass(frozen=True)
class FragmentAssemblyConfig:
    """Plan and refresh-gate parameters for a fragment assembly session."""

    total_fragments: int | None = None
    batch_size: int = 16
    pad_to_batch: bool = True
    late_grace_ms: int = 2500
    window_start_ms: int | None = None
    window_end_ms: int | None = None
    # The system only exposes a provisional (non-committing) ranking once both
    # the slot coverage and the usable-pair count clear these gates.
    min_preview_coverage: float = 0.5
    min_preview_pairs: int = 8
    # When the final slot arrives the system assembles and commits immediately.
    auto_commit: bool = True
    # Deduplicate identical canonical pair keys across overlapping fragments.
    dedup_pair_keys: bool = True

    def __post_init__(self) -> None:
        if self.total_fragments is not None and int(self.total_fragments) <= 0:
            raise ValueError("total_fragments must be >= 1 when provided")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        if not 0.0 <= float(self.min_preview_coverage) <= 1.0:
            raise ValueError("min_preview_coverage must be within [0, 1]")
        if self.min_preview_pairs < 0:
            raise ValueError("min_preview_pairs must be >= 0")
        if self.late_grace_ms < 0:
            raise ValueError("late_grace_ms must be >= 0")
        if (
            self.window_start_ms is not None
            and self.window_end_ms is not None
            and self.window_end_ms < self.window_start_ms
        ):
            raise ValueError("window_end_ms must be >= window_start_ms")


@dataclass(frozen=True)
class RefreshDecision:
    """System-computed answer to 'may the ranking refresh now?'."""

    action: str
    reason: str
    status: str
    received_slots: int
    total_slots: int | None
    coverage: float
    unique_pairs: int
    preview_allowed: bool
    ready: bool
    invalidated: bool
    decision_seq: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReceivedFragment:
    """One idempotently stored fragment slot."""

    fragment_index: int
    fragment_id: str
    digest: str
    pair_records: tuple[GearCandidatePair, ...]
    raw_record_count: int
    valid_pair_count: int
    arrival_seq: int
    received_ms: int


@dataclass(frozen=True)
class FragmentAck:
    """Acknowledgement returned after accepting (or deduplicating) a fragment."""

    session_id: str
    fragment_index: int
    fragment_id: str
    digest: str
    accepted: bool
    deduplicated: bool
    received_slots: int
    total_slots: int | None
    complete: bool
    status: str
    duplicate_pairs_skipped: int = 0
    decision: RefreshDecision | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return data


@dataclass(frozen=True)
class AssemblyResult:
    """Canonical slot-ordered assembly of all stored fragments."""

    session_id: str
    pairs: tuple[GearCandidatePair, ...]
    slot_order: tuple[int, ...]
    empty_slots: tuple[int, ...]
    missing_slots: tuple[int, ...]
    total_records: int
    duplicate_pairs_skipped: int
    window_stats: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class RankingEntry:
    """One deterministic fine-ranking row for a pairwise selection observation."""

    rank: int
    pair_id: str
    query_id: str
    pos_sku: str
    neg_sku: str
    catalog_shard: str
    score: float
    preference_prob: float
    gear_ratio: float
    provisional: bool = False
    quarantined: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FragmentBenchMetrics:
    """Throughput and peak-memory comparison: fragmented reassembly vs whole batch."""

    items: int
    fragment_count: int
    batch_size: int
    batch_elapsed_ms: float
    fragment_elapsed_ms: float
    batch_throughput_items_per_sec: float
    fragment_throughput_items_per_sec: float
    throughput_ratio: float
    batch_peak_memory_kb: float
    fragment_peak_memory_kb: float
    memory_ratio: float
    parity_max_weight_diff: float
    parity_max_order_mismatches: int
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FragmentScenarioOutcome:
    """Result of one fragment reassembly adversarial scenario."""

    scenario: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FragmentReplayReport:
    """Aggregated fragment reassembly verification report."""

    all_passed: bool
    scenarios: tuple[FragmentScenarioOutcome, ...]
    bench: FragmentBenchMetrics | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_passed": self.all_passed,
            "scenarios": [s.to_dict() for s in self.scenarios],
            "bench": self.bench.to_dict() if self.bench is not None else None,
        }
