"""Data contracts for parity verification, fault replay, and linear memory bench."""

from dataclasses import dataclass


@dataclass(frozen=True)
class FiveWayParityResult:
    """Comparison across single-item, micro-batch, full-batch, shuffled, and sharded modes."""

    passed: bool
    pair_count: int
    max_weight_diff: float
    max_loss_diff: float
    max_grad_diff: float
    mode_weights: dict[str, tuple[float, ...]]
    mode_losses: dict[str, float]


@dataclass(frozen=True)
class BenchMetrics:
    """Throughput, tail latency, and tracemalloc memory budget measurements."""

    items: int
    batch_size: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_memory_kb: float
    bytes_per_item: float
    linear_scaling_ratio: float


@dataclass(frozen=True)
class FaultScenarioOutcome:
    """Outcome of a single adversarial numerical or version-isolation replay check."""

    scenario: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class FaultReplayReport:
    """Aggregated adversarial fault-replay verification report."""

    all_passed: bool
    scenarios: tuple[FaultScenarioOutcome, ...]
