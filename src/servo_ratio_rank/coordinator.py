"""End-to-end orchestration across query ingestion, reduction, drift gate, and WAL."""

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

from servo_ratio_rank.backlash_pad_norm.contracts import NormPolicyConfig
from servo_ratio_rank.backlash_pad_norm.service import (
    compute_shard_moments,
    merge_channel_moments,
    normalize_gear_pairs,
)
from servo_ratio_rank.catalog_shard_red.contracts import ShardReductionConfig
from servo_ratio_rank.catalog_shard_red.service import (
    merge_shard_reductions,
    reduce_shard_pairwise,
)
from servo_ratio_rank.gear_parity_probe.service import (
    generate_synthetic_gear_pairs,
    verify_five_way_parity,
)
from servo_ratio_rank.gear_query_batch.contracts import (
    FEATURE_DIM,
    GearCandidatePair,
    WindowGateConfig,
)
from servo_ratio_rank.gear_query_batch.service import (
    parse_candidate_pair,
    slice_micro_batches,
)
from servo_ratio_rank.ratio_rank_accum.contracts import RankAccumConfig
from servo_ratio_rank.ratio_rank_accum.service import (
    accumulate_reduction,
    apply_accumulated_step,
    create_accum_state,
)
from servo_ratio_rank.reducer_ckpt_wal.contracts import StalePolicyError
from servo_ratio_rank.reducer_ckpt_wal.service import (
    ReducerWalLedger,
    compute_payload_digest,
)
from servo_ratio_rank.torque_drift_gate.contracts import DriftGatePolicy
from servo_ratio_rank.torque_drift_gate.service import evaluate_torque_drift_gate


def _load_defaults(config_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path else Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


class ServoRankCoordinator:
    """Coordinates versioned gearbox catalog ranking batches, gating, and WAL commits."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        config_path: str | Path | None = None,
    ) -> None:
        self.defaults = _load_defaults(config_path)
        default_policy = str(self.defaults.get("default_policy_version", "v1.0-baseline"))
        self.ledger = ReducerWalLedger(
            db_path=db_path,
            feature_dim=FEATURE_DIM,
            default_policy=default_policy,
        )

    def close(self) -> None:
        """Close underlying SQLite WAL ledger connection."""
        self.ledger.close()

    def get_state(self) -> dict[str, Any]:
        """Return active policy version, current revision, and latest checkpoint."""
        policy = self.ledger.get_active_policy()
        ckpt = self.ledger.get_latest_checkpoint(policy.policy_version)
        return {
            "active_policy": asdict(policy),
            "latest_checkpoint": asdict(ckpt),
            "revision": policy.revision,
        }

    def get_audit(self, limit: int = 50) -> dict[str, Any]:
        """Return recent batch commits, checkpoints, and audit events."""
        return self.ledger.audit_snapshot(limit=limit)

    def process_batch(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Ingest, normalize, reduce, gate, and commit a gearbox ranking candidate batch."""
        batch_id = str(payload.get("batch_id", "")).strip()
        if not batch_id:
            raise ValueError("batch_id is required")
        raw_items = payload.get("pairs")
        if raw_items is None:
            raw_items = payload.get("samples")
        if not isinstance(raw_items, list) or not raw_items:
            raise ValueError("pairs must be a non-empty list")

        active_policy = self.ledger.get_active_policy()
        requested_version = str(payload.get("policy_version") or active_policy.policy_version)
        if active_policy.frozen or not active_policy.active or requested_version != active_policy.policy_version:
            raise StalePolicyError(
                f"requested policy {requested_version} does not match active {active_policy.policy_version}"
            )

        expected_revision = payload.get("expected_revision")
        if expected_revision is not None:
            expected_revision = int(expected_revision)

        digest_source = {
            "batch_id": batch_id,
            "policy_version": requested_version,
            "batch_size": int(payload.get("batch_size", 16)),
            "pairs": raw_items,
        }
        payload_digest = compute_payload_digest(digest_source)

        pairs = [
            item if isinstance(item, GearCandidatePair) else parse_candidate_pair(item, default_policy=requested_version)
            for item in raw_items
        ]
        timestamps = [p.timestamp_ms for p in pairs if not p.is_padding]
        win_cfg_raw = self.defaults.get("window", {})
        win_start = int(payload.get("window_start_ms", min(timestamps) if timestamps else 0))
        win_end = int(payload.get("window_end_ms", max(timestamps) if timestamps else 0))
        late_grace = int(payload.get("late_grace_ms", win_cfg_raw.get("late_grace_ms", 2500)))
        max_batch_size = int(win_cfg_raw.get("max_batch_size", 512))
        batch_size = int(payload.get("batch_size", 16))
        pad_to_batch = bool(payload.get("pad_to_batch", True))

        gate_cfg = WindowGateConfig(
            window_start_ms=win_start,
            window_end_ms=win_end,
            late_grace_ms=late_grace,
            max_batch_size=max_batch_size,
        )
        ingest = slice_micro_batches(
            pairs,
            gate_cfg,
            batch_size=batch_size,
            pad_to_batch=pad_to_batch,
            policy_version=requested_version,
        )

        norm_raw = self.defaults.get("normalization", {})
        norm_cfg = NormPolicyConfig(
            policy_version=requested_version,
            min_scale_floor=float(norm_raw.get("min_scale_floor", 1e-8)),
            max_abs_feature=float(norm_raw.get("max_abs_feature", 1e13)),
            z_clip=float(norm_raw.get("z_clip", 20.0)),
            sentinels=tuple(float(x) for x in norm_raw.get("sentinels", (-9999.0, -999.0, -999.9, 1e30, -1e30))),
        )
        red_cfg = ShardReductionConfig(policy_version=requested_version)
        rank_raw = self.defaults.get("ranking", {})
        accum_cfg = RankAccumConfig(
            policy_version=requested_version,
            base_lr=float(rank_raw.get("base_lr", 0.06)),
            decay_rate=float(rank_raw.get("decay_rate", 0.96)),
            min_lr=float(rank_raw.get("min_lr", 0.0001)),
            l2_reg=float(rank_raw.get("l2_reg", 0.0001)),
            clip_norm=float(rank_raw.get("clip_norm", 4.0)),
        )
        gate_raw = self.defaults.get("drift_gate", {})
        drift_policy = DriftGatePolicy(
            policy_version=requested_version,
            max_parity_drift=float(gate_raw.get("max_parity_drift", 1e-8)),
            torque_spike_nm=float(gate_raw.get("torque_spike_nm", 4500.0)),
            backlash_spike_arcmin=float(gate_raw.get("backlash_spike_arcmin", 45.0)),
            residual_z_quarantine=float(gate_raw.get("residual_z_quarantine", 5.5)),
            long_tail_ratio_min=float(gate_raw.get("long_tail_ratio_min", 40.0)),
            tail_downweight=float(gate_raw.get("tail_downweight", 0.65)),
            max_quarantine_ratio=float(gate_raw.get("max_quarantine_ratio", 0.35)),
        )

        ckpt = self.ledger.get_latest_checkpoint(requested_version)
        if ingest.slices:
            shard_moments = [
                compute_shard_moments(sl.pairs, norm_cfg, active_policy=active_policy)
                for sl in ingest.slices
            ]
            global_moments = merge_channel_moments(shard_moments)
        else:
            global_moments = compute_shard_moments((), norm_cfg, active_policy=active_policy)

        state = create_accum_state(ckpt.weights, policy_version=requested_version, step=ckpt.step)
        slice_reds = []
        norm_isolated = 0
        for sl in ingest.slices:
            normed, n_stats = normalize_gear_pairs(
                sl.pairs,
                norm_cfg,
                precomputed_moments=global_moments,
                active_policy=active_policy,
            )
            norm_isolated += n_stats.isolated_sentinel_coords
            red = reduce_shard_pairwise(
                normed,
                ckpt.weights,
                red_cfg,
                shard_id=f"slice-{sl.slice_index}",
                active_policy=active_policy,
            )
            slice_reds.append(red)
            state = accumulate_reduction(state, red, active_policy=active_policy)

        next_state, step_report = apply_accumulated_step(state, accum_cfg, active_policy=active_policy)

        if slice_reds:
            merged_red = merge_shard_reductions(slice_reds, requested_version, active_policy=active_policy)
            norm_full, _ = normalize_gear_pairs(
                ingest.accepted_pairs,
                norm_cfg,
                precomputed_moments=global_moments,
                active_policy=active_policy,
            )
            full_red = reduce_shard_pairwise(
                norm_full,
                ckpt.weights,
                red_cfg,
                shard_id="full-ref",
                active_policy=active_policy,
            )
            parity_drift = max(
                (float(abs(merged_red.grad_sum[k] - full_red.grad_sum[k])) for k in range(FEATURE_DIM)),
                default=0.0,
            )
        else:
            merged_red = reduce_shard_pairwise((), ckpt.weights, red_cfg, active_policy=active_policy)
            parity_drift = 0.0

        gate_decision = evaluate_torque_drift_gate(
            merged_red,
            step_report,
            parity_drift,
            drift_policy,
            active_policy=active_policy,
        )

        # Re-reduce cleanly with quarantine/downweight overrides when anomalies were flagged
        if gate_decision.quarantined_pairs or gate_decision.downweighted_tail_pairs:
            clean_state = create_accum_state(ckpt.weights, policy_version=requested_version, step=ckpt.step)
            for sl in ingest.slices:
                normed, _ = normalize_gear_pairs(
                    sl.pairs,
                    norm_cfg,
                    precomputed_moments=global_moments,
                    active_policy=active_policy,
                )
                red = reduce_shard_pairwise(
                    normed,
                    ckpt.weights,
                    red_cfg,
                    shard_id=f"clean-{sl.slice_index}",
                    active_policy=active_policy,
                    weight_overrides=gate_decision.weight_overrides,
                )
                clean_state = accumulate_reduction(clean_state, red, active_policy=active_policy)
            next_state, step_report = apply_accumulated_step(clean_state, accum_cfg, active_policy=active_policy)

        committed_weights = next_state.weights if gate_decision.approved else ckpt.weights
        committed_step = next_state.step if gate_decision.approved else ckpt.step
        moments_payload = {
            "means": [str(m.mean) for m in global_moments],
            "counts": [m.count for m in global_moments],
        }
        metrics_payload = {
            "accepted_count": ingest.accepted_count,
            "rejected_future": ingest.rejected_future,
            "rejected_expired": ingest.rejected_expired,
            "isolated_coords": norm_isolated,
            "mean_loss": step_report.mean_loss,
            "quarantined_shards": list(gate_decision.quarantined_shards),
            "downweighted_tail_pairs": list(gate_decision.downweighted_tail_pairs),
        }

        receipt = self.ledger.commit_batch(
            batch_id=batch_id,
            policy_version=requested_version,
            payload_digest=payload_digest,
            expected_revision=expected_revision,
            step=committed_step,
            weights=committed_weights,
            moments=moments_payload,
            pair_count=ingest.accepted_count,
            quarantined_count=len(gate_decision.quarantined_pairs),
            parity_drift=parity_drift,
            decision=gate_decision.decision,
            metrics=metrics_payload,
        )

        return {
            "receipt": asdict(receipt),
            "ingestion": {
                "total_received": ingest.total_received,
                "accepted_count": ingest.accepted_count,
                "rejected_future": ingest.rejected_future,
                "rejected_expired": ingest.rejected_expired,
                "rejected_invalid": ingest.rejected_invalid,
                "padding_slots_added": ingest.padding_slots_added,
                "slice_count": len(ingest.slices),
            },
            "normalization": {
                "isolated_sentinel_coords": norm_isolated,
            },
            "step": asdict(step_report),
            "gate": {
                "decision": gate_decision.decision,
                "approved": gate_decision.approved,
                "parity_drift": gate_decision.parity_drift,
                "quarantine_ratio": gate_decision.quarantine_ratio,
                "quarantined_shards": list(gate_decision.quarantined_shards),
                "quarantined_pairs": list(gate_decision.quarantined_pairs),
                "downweighted_tail_pairs": list(gate_decision.downweighted_tail_pairs),
            },
            "weights": list(committed_weights),
        }

    def rollback_policy(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Roll back to a prior ranking policy version and freeze superseded artifacts."""
        target = str(payload.get("target_version", "")).strip()
        if not target:
            raise ValueError("target_version is required")
        expected_revision = payload.get("expected_revision")
        if expected_revision is not None:
            expected_revision = int(expected_revision)
        reason = str(payload.get("reason", "api_rollback"))
        rb = self.ledger.rollback_policy(target, expected_revision=expected_revision, reason=reason)
        return {"rollback": asdict(rb)}

    def retract_batch(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Retract a late committed batch and cascade-freeze dependent checkpoints."""
        batch_id = str(payload.get("batch_id", "")).strip()
        if not batch_id:
            raise ValueError("batch_id is required")
        expected_revision = payload.get("expected_revision")
        if expected_revision is not None:
            expected_revision = int(expected_revision)
        reason = str(payload.get("reason", "late_retraction"))
        res = self.ledger.retract_late_batch(batch_id, expected_revision=expected_revision, reason=reason)
        return {"retraction": asdict(res)}

    def run_demo(self, items: int = 48, batch_size: int = 8) -> dict[str, Any]:
        """Run end-to-end synthetic batch commit and five-way parity diagnostics."""
        pairs = generate_synthetic_gear_pairs(items, seed=42, include_padding=True, include_sentinels=True)
        parity = verify_five_way_parity(pairs, seed=7)
        batch_res = self.process_batch(
            {
                "batch_id": "DEMO-GEAR-001",
                "policy_version": self.ledger.get_active_policy().policy_version,
                "expected_revision": self.ledger.get_active_policy().revision,
                "batch_size": batch_size,
                "pairs": [asdict(p) for p in pairs],
            }
        )
        return {
            "demo_batch": batch_res,
            "five_way_parity": {
                "passed": parity.passed,
                "max_weight_diff": parity.max_weight_diff,
                "max_loss_diff": parity.max_loss_diff,
                "max_grad_diff": parity.max_grad_diff,
            },
        }
