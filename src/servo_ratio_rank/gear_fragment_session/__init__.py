"""Order-invariant fragmented sample-set reassembly with system refresh timing.

Public surface for the fragment session subsystem:

- ``FragmentSessionStore``: thread-safe idempotent fragment slots and assembly.
- ``FragmentAssemblyConfig`` / ``RefreshDecision`` / ``FragmentAck``: contracts.
- ``build_pair_ranking`` / ``ranking_from_normalized``: deterministic fine ranking.
- ``run_fragment_assembly_replay`` / ``run_fragment_bench``: verification helpers.
"""

from servo_ratio_rank.gear_fragment_session.contracts import (
    ACTION_COMMIT,
    ACTION_PREVIEW,
    ACTION_WAIT,
    AssemblyResult,
    FragmentAck,
    FragmentAssemblyConfig,
    FragmentBenchMetrics,
    FragmentReplayReport,
    FragmentScenarioOutcome,
    FragmentSessionError,
    FragmentSessionInvalidatedError,
    FragmentSessionNotFoundError,
    FragmentSlotConflictError,
    RankingEntry,
    ReceivedFragment,
    RefreshDecision,
    SESSION_COLLECTING,
    SESSION_COMMITTED,
    SESSION_INVALIDATED,
    SESSION_OPEN,
    SESSION_READY,
)
from servo_ratio_rank.gear_fragment_session.service import (
    FragmentSession,
    FragmentSessionStore,
    build_pair_ranking,
    compare_rankings,
    fragment_content_digest,
    ranking_from_normalized,
    ranking_order_signature,
)

__all__ = [
    "ACTION_COMMIT",
    "ACTION_PREVIEW",
    "ACTION_WAIT",
    "AssemblyResult",
    "FragmentAck",
    "FragmentAssemblyConfig",
    "FragmentBenchMetrics",
    "FragmentReplayReport",
    "FragmentScenarioOutcome",
    "FragmentSession",
    "FragmentSessionError",
    "FragmentSessionInvalidatedError",
    "FragmentSessionNotFoundError",
    "FragmentSessionStore",
    "FragmentSlotConflictError",
    "RankingEntry",
    "ReceivedFragment",
    "RefreshDecision",
    "SESSION_COLLECTING",
    "SESSION_COMMITTED",
    "SESSION_INVALIDATED",
    "SESSION_OPEN",
    "SESSION_READY",
    "build_pair_ranking",
    "compare_rankings",
    "fragment_content_digest",
    "ranking_from_normalized",
    "ranking_order_signature",
    "run_fragment_assembly_replay",
    "run_fragment_bench",
]


def __getattr__(name: str):
    # Lazy import so importing contracts/service stays cheap and avoids cycles.
    if name in ("run_fragment_assembly_replay", "run_fragment_bench"):
        from servo_ratio_rank.gear_fragment_session.replay import (
            run_fragment_assembly_replay,
            run_fragment_bench,
        )

        return {"run_fragment_assembly_replay": run_fragment_assembly_replay,
                "run_fragment_bench": run_fragment_bench}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
