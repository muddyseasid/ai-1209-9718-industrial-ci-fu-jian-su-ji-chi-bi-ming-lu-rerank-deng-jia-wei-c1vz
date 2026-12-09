"""Five-way parity verifier, adversarial fault replay, and linear scaling benchmark."""

from servo_ratio_rank.gear_parity_probe.contracts import (
    BenchMetrics,
    FaultReplayReport,
    FaultScenarioOutcome,
    FiveWayParityResult,
)
from servo_ratio_rank.gear_parity_probe.service import (
    generate_synthetic_gear_pairs,
    run_fault_replay,
    run_linear_scaling_bench,
    verify_five_way_parity,
)

__all__ = [
    "BenchMetrics",
    "FaultReplayReport",
    "FaultScenarioOutcome",
    "FiveWayParityResult",
    "generate_synthetic_gear_pairs",
    "run_fault_replay",
    "run_linear_scaling_bench",
    "verify_five_way_parity",
]
