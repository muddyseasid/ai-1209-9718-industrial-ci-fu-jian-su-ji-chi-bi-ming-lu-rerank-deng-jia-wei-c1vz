"""Alias package for :mod:`servo_ratio_rank.gear_fragment_session`."""

from servo_ratio_rank.gear_fragment_assembly.contracts import *  # noqa: F401,F403
from servo_ratio_rank.gear_fragment_assembly.service import *  # noqa: F401,F403
from servo_ratio_rank.gear_fragment_assembly.service import (  # noqa: F401
    FragmentSessionStore,
    FragmentSession,
    FragmentAssemblyConfig as _Cfg,
)


def run_fragment_assembly_replay(*args, **kwargs):
    from servo_ratio_rank.gear_fragment_session.replay import run_fragment_assembly_replay as _run

    return _run(*args, **kwargs)


def run_fragment_bench(*args, **kwargs):
    from servo_ratio_rank.gear_fragment_session.replay import run_fragment_bench as _run

    return _run(*args, **kwargs)


__all__ = [
    "FragmentSessionStore",
    "FragmentSession",
    "FragmentAssemblyConfig",
    "RefreshDecision",
    "FragmentAck",
    "AssemblyResult",
    "RankingEntry",
    "ReceivedFragment",
    "FragmentBenchMetrics",
    "FragmentReplayReport",
    "FragmentScenarioOutcome",
    "FragmentSessionError",
    "FragmentSessionNotFoundError",
    "FragmentSessionInvalidatedError",
    "FragmentSlotConflictError",
    "SESSION_OPEN",
    "SESSION_COLLECTING",
    "SESSION_READY",
    "SESSION_COMMITTED",
    "SESSION_INVALIDATED",
    "ACTION_WAIT",
    "ACTION_PREVIEW",
    "ACTION_COMMIT",
    "build_pair_ranking",
    "ranking_from_normalized",
    "compare_rankings",
    "ranking_order_signature",
    "run_fragment_assembly_replay",
    "run_fragment_bench",
]
