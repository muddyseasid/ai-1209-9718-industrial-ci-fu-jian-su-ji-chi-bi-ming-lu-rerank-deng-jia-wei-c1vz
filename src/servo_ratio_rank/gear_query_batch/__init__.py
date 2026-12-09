"""Servo gearbox candidate-pair query batch ingestion and micro-batch slicing."""

from servo_ratio_rank.gear_query_batch.contracts import (
    FEATURE_DIM,
    BatchIngestionReport,
    GearCandidatePair,
    MicroBatchSlice,
    WindowGateConfig,
)
from servo_ratio_rank.gear_query_batch.service import (
    apply_window_gate,
    make_padding_pair,
    parse_candidate_pair,
    slice_micro_batches,
)

__all__ = [
    "FEATURE_DIM",
    "BatchIngestionReport",
    "GearCandidatePair",
    "MicroBatchSlice",
    "WindowGateConfig",
    "apply_window_gate",
    "make_padding_pair",
    "parse_candidate_pair",
    "slice_micro_batches",
]
