"""Fragment/session helpers co-located with the query-batch ingestion package.

Full re-export of the canonical :mod:`servo_ratio_rank.gear_fragment_session`
public API for callers that consider fragmented uploads part of query ingestion.
"""

from servo_ratio_rank.gear_fragment_session.contracts import *  # noqa: F401,F403
from servo_ratio_rank.gear_fragment_session.service import *  # noqa: F401,F403
from servo_ratio_rank.gear_fragment_session.service import (  # noqa: F401
    FragmentAssembler,
    FragmentSession,
    FragmentSessionStore,
    build_pair_ranking,
    canonical_assemble,
    compare_rankings,
    decide_refresh,
    digest_assembled_batch,
    digest_parsed_fragment,
    assemble_fragments,
    fragment_content_digest,
    ranking_from_normalized,
    ranking_order_signature,
)

FragmentUploadSession = FragmentSession
FragmentUploadStore = FragmentSessionStore
FragmentReassemblyStore = FragmentSessionStore
FragmentManager = FragmentSessionStore


def run_fragment_assembly_replay(*args, **kwargs):
    from servo_ratio_rank.gear_fragment_session.replay import run_fragment_assembly_replay as _run

    return _run(*args, **kwargs)


def run_fragment_bench(*args, **kwargs):
    from servo_ratio_rank.gear_fragment_session.replay import run_fragment_bench as _run

    return _run(*args, **kwargs)
