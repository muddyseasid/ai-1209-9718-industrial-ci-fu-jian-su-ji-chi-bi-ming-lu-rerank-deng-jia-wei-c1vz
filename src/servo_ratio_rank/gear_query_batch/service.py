"""Ingestion, timestamp window gating, and micro-batch slicing for gearbox queries."""

from typing import Any, Iterable

from servo_ratio_rank.gear_query_batch.contracts import (
    FEATURE_DIM,
    BatchIngestionReport,
    GearCandidatePair,
    MicroBatchSlice,
    WindowGateConfig,
)


def _coerce_feature_tuple(raw: Any, label: str) -> tuple[float, ...]:
    if not isinstance(raw, (list, tuple)) or len(raw) != FEATURE_DIM:
        raise ValueError(f"{label} must have length {FEATURE_DIM}")
    return tuple(float(v) for v in raw)


def parse_candidate_pair(raw: dict[str, Any], default_policy: str = "v1.0-baseline") -> GearCandidatePair:
    """Validate and convert a raw dictionary payload into a GearCandidatePair."""
    if not isinstance(raw, dict):
        raise ValueError("candidate pair record must be a mapping")
    is_padding = bool(raw.get("is_padding", False))
    pair_id = str(raw.get("pair_id", "")).strip()
    query_id = str(raw.get("query_id", "")).strip()
    pos_sku = str(raw.get("pos_sku", "")).strip()
    neg_sku = str(raw.get("neg_sku", "")).strip()
    shard = str(raw.get("catalog_shard", "shard-default")).strip() or "shard-default"
    if not is_padding and (not pair_id or not query_id or not pos_sku or not neg_sku):
        raise ValueError("pair_id, query_id, pos_sku, and neg_sku are required for non-padding pairs")

    pos_features = _coerce_feature_tuple(raw.get("pos_features"), "pos_features")
    neg_features = _coerce_feature_tuple(raw.get("neg_features"), "neg_features")
    pair_weight = float(raw.get("pair_weight", 0.0 if is_padding else 1.0))
    if pair_weight < 0.0:
        raise ValueError("pair_weight must be non-negative")

    return GearCandidatePair(
        pair_id=pair_id or "PAD-SLOT",
        query_id=query_id or "PAD-QUERY",
        pos_sku=pos_sku or "PAD-POS",
        neg_sku=neg_sku or "PAD-NEG",
        catalog_shard=shard,
        timestamp_ms=int(raw.get("timestamp_ms", 0)),
        policy_version=str(raw.get("policy_version") or default_policy),
        pos_features=pos_features,
        neg_features=neg_features,
        gear_ratio=float(raw.get("gear_ratio", 10.0)),
        nominal_torque_nm=float(raw.get("nominal_torque_nm", 120.0)),
        nominal_backlash_arcmin=float(raw.get("nominal_backlash_arcmin", 3.0)),
        pair_weight=0.0 if is_padding else pair_weight,
        is_padding=is_padding,
    )


def make_padding_pair(
    slot_index: int,
    policy_version: str,
    timestamp_ms: int,
    catalog_shard: str = "shard-pad",
) -> GearCandidatePair:
    """Create an inert padding negative-candidate slot with zero weight."""
    zeros = (0.0,) * FEATURE_DIM
    return GearCandidatePair(
        pair_id=f"PAD-{slot_index:05d}",
        query_id="PAD-QUERY",
        pos_sku="PAD-POS",
        neg_sku="PAD-NEG",
        catalog_shard=catalog_shard,
        timestamp_ms=timestamp_ms,
        policy_version=policy_version,
        pos_features=zeros,
        neg_features=zeros,
        gear_ratio=0.0,
        nominal_torque_nm=0.0,
        nominal_backlash_arcmin=0.0,
        pair_weight=0.0,
        is_padding=True,
    )


def apply_window_gate(
    pairs: Iterable[GearCandidatePair],
    config: WindowGateConfig,
) -> tuple[tuple[GearCandidatePair, ...], dict[str, int]]:
    """Filter candidate pairs strictly within [window_start_ms - late_grace_ms, window_end_ms]."""
    lower_bound = config.window_start_ms - config.late_grace_ms
    accepted: list[GearCandidatePair] = []
    stats = {
        "total_received": 0,
        "rejected_future": 0,
        "rejected_expired": 0,
        "rejected_invalid": 0,
    }
    for pair in pairs:
        stats["total_received"] += 1
        if pair.is_padding:
            accepted.append(pair)
            continue
        if not pair.query_id or not pair.pos_sku or not pair.neg_sku or pair.pos_sku == pair.neg_sku:
            stats["rejected_invalid"] += 1
            continue
        if len(pair.pos_features) != FEATURE_DIM or len(pair.neg_features) != FEATURE_DIM:
            stats["rejected_invalid"] += 1
            continue
        if pair.timestamp_ms > config.window_end_ms:
            stats["rejected_future"] += 1
            continue
        if pair.timestamp_ms < lower_bound:
            stats["rejected_expired"] += 1
            continue
        accepted.append(pair)
    return tuple(accepted), stats


def slice_micro_batches(
    pairs: Iterable[GearCandidatePair],
    config: WindowGateConfig,
    batch_size: int = 16,
    pad_to_batch: bool = False,
    policy_version: str | None = None,
) -> BatchIngestionReport:
    """Apply window gate and partition accepted candidate pairs into micro-batch slices."""
    if batch_size <= 0 or batch_size > config.max_batch_size:
        raise ValueError(f"batch_size must be in [1, {config.max_batch_size}]")

    accepted, stats = apply_window_gate(pairs, config)
    slices: list[MicroBatchSlice] = []
    padding_added = 0

    for idx in range(0, len(accepted), batch_size):
        chunk = list(accepted[idx : idx + batch_size])
        if pad_to_batch and len(chunk) < batch_size:
            ref_policy = policy_version or chunk[0].policy_version
            need = batch_size - len(chunk)
            for p_idx in range(need):
                chunk.append(
                    make_padding_pair(
                        slot_index=idx + len(chunk) + p_idx,
                        policy_version=ref_policy,
                        timestamp_ms=config.window_end_ms,
                    )
                )
            padding_added += need
        valid_count = sum(1 for item in chunk if not item.is_padding)
        pad_count = len(chunk) - valid_count
        slices.append(
            MicroBatchSlice(
                slice_index=len(slices),
                pairs=tuple(chunk),
                valid_count=valid_count,
                padding_count=pad_count,
            )
        )

    return BatchIngestionReport(
        accepted_pairs=accepted,
        slices=tuple(slices),
        total_received=stats["total_received"],
        accepted_count=len(accepted),
        rejected_future=stats["rejected_future"],
        rejected_expired=stats["rejected_expired"],
        rejected_invalid=stats["rejected_invalid"],
        padding_slots_added=padding_added,
    )
