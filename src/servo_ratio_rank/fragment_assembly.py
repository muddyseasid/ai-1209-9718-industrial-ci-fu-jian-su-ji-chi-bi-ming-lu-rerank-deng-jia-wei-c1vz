"""Compatibility alias for the fragment reassembly subsystem.

The canonical implementation lives in
:mod:`servo_ratio_rank.gear_fragment_session`; this module re-exports its
public surface so callers/tests can import the capability under the
``fragment_assembly`` name as well.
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
    digest_assembled_batch,
    digest_parsed_fragment,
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
    "digest_assembled_batch",
    "digest_parsed_fragment",
    "fragment_content_digest",
    "ranking_from_normalized",
    "ranking_order_signature",
]


def run_fragment_assembly_replay(*args, **kwargs):
    from servo_ratio_rank.gear_fragment_session.replay import run_fragment_assembly_replay as _run

    return _run(*args, **kwargs)


def run_fragment_bench(*args, **kwargs):
    from servo_ratio_rank.gear_fragment_session.replay import run_fragment_bench as _run

    return _run(*args, **kwargs)
