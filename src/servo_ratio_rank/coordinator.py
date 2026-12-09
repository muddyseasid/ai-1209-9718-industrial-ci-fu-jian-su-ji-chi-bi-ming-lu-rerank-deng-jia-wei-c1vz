"""End-to-end orchestration across query ingestion, reduction, drift gate, and WAL.

In addition to the one-shot :meth:`process_batch` path, the coordinator owns a
:class:`~servo_ratio_rank.gear_fragment_session.service.FragmentSessionStore`
that reassembles split ``(query_id, pos_sku, neg_sku)`` selection samples.  A
fragment session only advances the ranking ledger once -- when the system
decides the logical sample set is complete -- and then it delegates to the
exact same :meth:`_execute_batch` pipeline as a whole-batch submission.  Partial
refreshes are read-only previews scored from the last stable checkpoint.
"""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import threading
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
from servo_ratio_rank.gear_fragment_session.contracts import (
    FragmentAssemblyConfig,
    SESSION_COMMITTED,
    SESSION_INVALIDATED,
)
from servo_ratio_rank.gear_fragment_session.service import (
    FragmentSessionStore,
    build_pair_ranking,
    digest_assembled_batch,
    ranking_from_normalized,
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


@dataclass(frozen=True)
class _BatchArtifacts:
    """Pipeline by-products reused by fragment final ranking without re-running."""

    norm_full: tuple[Any, ...]
    accepted_pairs: tuple[GearCandidatePair, ...]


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
        # Serializes session state transitions against rollback/commit so an
        # outstanding query can never survive a policy rollback or double commit.
        self._session_lock = threading.RLock()
        self.fragment_store = FragmentSessionStore()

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

    # ------------------------------------------------------------------
    # Configuration builders (single source of defaults for every path)
    # ------------------------------------------------------------------

    def _norm_config(self, policy_version: str) -> NormPolicyConfig:
        norm_raw = self.defaults.get("normalization", {})
        return NormPolicyConfig(
            policy_version=policy_version,
            min_scale_floor=float(norm_raw.get("min_scale_floor", 1e-8)),
            max_abs_feature=float(norm_raw.get("max_abs_feature", 1e13)),
            z_clip=float(norm_raw.get("z_clip", 20.0)),
            sentinels=tuple(float(x) for x in norm_raw.get("sentinels", (-9999.0, -999.0, -999.9, 1e30, -1e30))),
        )

    def _accum_config(self, policy_version: str) -> RankAccumConfig:
        rank_raw = self.defaults.get("ranking", {})
        return RankAccumConfig(
            policy_version=policy_version,
            base_lr=float(rank_raw.get("base_lr", 0.06)),
            decay_rate=float(rank_raw.get("decay_rate", 0.96)),
            min_lr=float(rank_raw.get("min_lr", 0.0001)),
            l2_reg=float(rank_raw.get("l2_reg", 0.0001)),
            clip_norm=float(rank_raw.get("clip_norm", 4.0)),
        )

    def _drift_policy(self, policy_version: str) -> DriftGatePolicy:
        gate_raw = self.defaults.get("drift_gate", {})
        return DriftGatePolicy(
            policy_version=policy_version,
            max_parity_drift=float(gate_raw.get("max_parity_drift", 1e-8)),
            torque_spike_nm=float(gate_raw.get("torque_spike_nm", 4500.0)),
            backlash_spike_arcmin=float(gate_raw.get("backlash_spike_arcmin", 45.0)),
            residual_z_quarantine=float(gate_raw.get("residual_z_quarantine", 5.5)),
            long_tail_ratio_min=float(gate_raw.get("long_tail_ratio_min", 40.0)),
            tail_downweight=float(gate_raw.get("tail_downweight", 0.65)),
            max_quarantine_ratio=float(gate_raw.get("max_quarantine_ratio", 0.35)),
        )

    def _window_defaults(self) -> tuple[int, int]:
        win_cfg_raw = self.defaults.get("window", {})
        return int(win_cfg_raw.get("late_grace_ms", 2500)), int(win_cfg_raw.get("max_batch_size", 512))

    # ------------------------------------------------------------------
    # Whole-batch pipeline (unchanged contract; also the fragment commit path)
    # ------------------------------------------------------------------

    def process_batch(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Ingest, normalize, reduce, gate, and commit a gearbox ranking batch."""
        with self._session_lock:
            response, _artifacts = self._execute_batch(payload)
        return response

    def _execute_batch(self, payload: dict[str, Any]) -> tuple[dict[str, Any], _BatchArtifacts]:
        """Run the full deterministic pipeline and return response plus artifacts."""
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
        # Server-driven fragment commits may supply a compact fingerprint
        # digest over the canonical assembled pair set; otherwise digest the
        # raw payload exactly like the public batch endpoint.
        payload_digest = payload.get("payload_digest")
        payload_digest = str(payload_digest) if payload_digest else compute_payload_digest(digest_source)

        pairs = [
            item if isinstance(item, GearCandidatePair) else parse_candidate_pair(item, default_policy=requested_version)
            for item in raw_items
        ]
        timestamps = [p.timestamp_ms for p in pairs if not p.is_padding]
        _late_grace_default, max_batch_size = self._window_defaults()
        win_start = int(payload.get("window_start_ms", min(timestamps) if timestamps else 0))
        win_end = int(payload.get("window_end_ms", max(timestamps) if timestamps else 0))
        late_grace = int(payload.get("late_grace_ms", _late_grace_default))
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

        norm_cfg = self._norm_config(requested_version)
        red_cfg = ShardReductionConfig(policy_version=requested_version)
        accum_cfg = self._accum_config(requested_version)
        drift_policy = self._drift_policy(requested_version)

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

        norm_full: tuple[Any, ...] = ()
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

        response = {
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
        artifacts = _BatchArtifacts(norm_full=norm_full, accepted_pairs=ingest.accepted_pairs)
        return response, artifacts

    # ------------------------------------------------------------------
    # Fragment session API (system decides refresh timing)
    # ------------------------------------------------------------------

    def _fragment_config(self, payload: dict[str, Any], policy_version: str) -> FragmentAssemblyConfig:
        _late_grace_default, max_batch_size = self._window_defaults()
        total = payload.get("total_fragments", payload.get("fragment_count"))
        if total is not None:
            total = int(total)
        batch_size = int(payload.get("batch_size", 16))
        if batch_size > max_batch_size:
            raise ValueError(f"batch_size must be in [1, {max_batch_size}]")

        def _opt_int(key: str) -> int | None:
            value = payload.get(key)
            return int(value) if value is not None else None

        return FragmentAssemblyConfig(
            total_fragments=total,
            batch_size=batch_size,
            pad_to_batch=bool(payload.get("pad_to_batch", True)),
            late_grace_ms=int(payload.get("late_grace_ms", _late_grace_default)),
            window_start_ms=_opt_int("window_start_ms"),
            window_end_ms=_opt_int("window_end_ms"),
            min_preview_coverage=float(payload.get("min_preview_coverage", 0.5)),
            min_preview_pairs=int(payload.get("min_preview_pairs", 8)),
            auto_commit=bool(payload.get("auto_commit", True)),
            dedup_pair_keys=bool(payload.get("dedup_pair_keys", True)),
        )

    @staticmethod
    def _assembly_dict(assembly: Any) -> dict[str, Any]:
        return {
            "session_id": assembly.session_id,
            "slot_order": list(assembly.slot_order),
            "empty_slots": list(assembly.empty_slots),
            "missing_slots": list(assembly.missing_slots),
            "total_records": assembly.total_records,
            "assembled_pairs": len(assembly.pairs),
            "duplicate_pairs_skipped": assembly.duplicate_pairs_skipped,
        }

    def create_fragment_session(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Create a fragment assembly plan for one logical selection sample set."""
        if not isinstance(payload, dict):
            raise ValueError("request body must be an object")
        with self._session_lock:
            active_policy = self.ledger.get_active_policy()
            requested_version = str(payload.get("policy_version") or active_policy.policy_version)
            if active_policy.frozen or not active_policy.active or requested_version != active_policy.policy_version:
                raise StalePolicyError(
                    f"requested policy {requested_version} does not match active {active_policy.policy_version}"
                )
            config = self._fragment_config(payload, requested_version)
            session = self.fragment_store.create_session(
                session_id=payload.get("session_id") or payload.get("fragment_session_id"),
                policy_version=requested_version,
                created_revision=active_policy.revision,
                config=config,
            )
            view = self.fragment_store.view(session)
            view["created"] = not session.create_deduplicated
            view["refresh"] = view.get("refresh_decision")
            return view

    def upload_fragment(
        self,
        payload: dict[str, Any],
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Accept one fragment; dedup resends; auto-commit when the system sees
        the plan complete.  Partial uploads never advance ranking weights."""
        if not isinstance(payload, dict):
            raise ValueError("request body must be an object")
        sid = session_id or payload.get("session_id") or payload.get("fragment_session_id")
        if not sid:
            raise ValueError("session_id is required")

        with self._session_lock:
            session = self.fragment_store.get_session(str(sid))
            active_policy = self.ledger.get_active_policy()
            self.fragment_store.assert_live(session, active_policy)

            raw_pairs = payload.get("pairs")
            if raw_pairs is None:
                raw_pairs = payload.get("samples")
            session, ack = self.fragment_store.add_fragment(
                session.session_id,
                raw_pairs=raw_pairs if raw_pairs is not None else [],
                fragment_index=payload.get("fragment_index", payload.get("index")),
                fragment_id=payload.get("fragment_id") or payload.get("fragment_key"),
                digest=payload.get("payload_digest") or payload.get("fragment_digest"),
                total_fragments=payload.get("total_fragments", payload.get("fragment_count")),
            )

            result: dict[str, Any] = {
                "session_id": session.session_id,
                "mode": "collecting",
                "ack": ack.to_dict(),
                "refresh": ack.decision.to_dict() if ack.decision is not None else None,
                "commit": None,
                "ranking": [],
                "assembly": None,
            }

            if ack.complete and session.config.auto_commit and session.status != SESSION_COMMITTED:
                finalized = self._finalize_session_locked(session)
                result["mode"] = "committed"
                result["commit"] = finalized["commit"]
                result["ranking"] = finalized["ranking"]
                result["assembly"] = finalized["assembly"]
            elif session.status == SESSION_COMMITTED:
                result["mode"] = "committed"
                result["commit"] = session.commit_result
                result["ranking"] = list(session.ranking or ())
                result["assembly"] = self._session_assembly_summary(session)
            else:
                decision = self.fragment_store.decide(session)
                if decision.action == "PREVIEW" and bool(payload.get("preview", False)):
                    preview = self._build_preview_locked(session)
                    result["mode"] = "preview"
                    result["preview"] = preview
            result["session"] = self.fragment_store.view(session)
            return result

    # Aliases for the varied vocabulary used by callers/tests.
    submit_fragment = upload_fragment
    add_fragment = upload_fragment
    upload_fragment_batch = upload_fragment
    submit_fragment_batch = upload_fragment

    def get_fragment_session(self, session_id: str | dict[str, Any]) -> dict[str, Any]:
        """Return the current assembly status, system decision, and any result."""
        if isinstance(session_id, dict):
            session_id = session_id.get("session_id") or session_id.get("fragment_session_id")
        if not session_id:
            raise ValueError("session_id is required")
        with self._session_lock:
            session = self.fragment_store.get_session(str(session_id))
            active_policy = self.ledger.get_active_policy()
            if session.status not in (SESSION_COMMITTED, SESSION_INVALIDATED):
                if active_policy.frozen or not active_policy.active or active_policy.policy_version != session.policy_version:
                    self.fragment_store.invalidate_session(
                        session.session_id,
                        f"active policy changed to {active_policy.policy_version}",
                    )
            return self.fragment_store.view(session)

    def list_fragment_sessions(self) -> dict[str, Any]:
        """List all known fragment sessions with lightweight views."""
        with self._session_lock:
            sessions = [
                self.fragment_store.view(self.fragment_store.get_session(sid))
                for sid in self.fragment_store.list_session_ids()
            ]
            return {"sessions": sessions, "count": len(sessions)}

    def refresh_fragment_session(self, payload: dict[str, Any] | str) -> dict[str, Any]:
        """System-driven refresh entry point.

        ``mode="auto"`` (default): commit when complete; serve a gated
        provisional preview when coverage is sufficient; otherwise return a
        ``WAIT`` decision without producing a ranking.  ``mode="commit"``
        finalizes a complete (or open-ended) session; ``mode="preview"`` forces
        a read-only provisional ranking from received fragments.
        """
        if isinstance(payload, str):
            payload = {"session_id": payload}
        if not isinstance(payload, dict):
            raise ValueError("request body must be an object")
        sid = payload.get("session_id") or payload.get("fragment_session_id")
        if not sid:
            raise ValueError("session_id is required")
        mode = str(payload.get("mode") or "auto").strip().lower()

        with self._session_lock:
            session = self.fragment_store.get_session(str(sid))
            active_policy = self.ledger.get_active_policy()
            self.fragment_store.assert_live(session, active_policy)

            if session.status == SESSION_COMMITTED:
                return {
                    "session_id": session.session_id,
                    "mode": "committed",
                    "refresh": self.fragment_store.decide(session).to_dict(),
                    "commit": session.commit_result,
                    "ranking": list(session.ranking or ()),
                    "assembly": self._session_assembly_summary(session),
                    "session": self.fragment_store.view(session),
                }

            decision = self.fragment_store.decide(session)
            if mode == "commit" or (mode == "auto" and decision.action == "COMMIT"):
                if session.config.total_fragments is not None and not session.is_complete():
                    raise ValueError(
                        f"session {session.session_id} incomplete: "
                        f"missing slots {list(session.missing_slots())}"
                    )
                finalized = self._finalize_session_locked(session)
                return {
                    "session_id": session.session_id,
                    "mode": "committed",
                    "refresh": self.fragment_store.decide(session).to_dict(),
                    "commit": finalized["commit"],
                    "ranking": finalized["ranking"],
                    "assembly": finalized["assembly"],
                    "session": self.fragment_store.view(session),
                }

            if mode == "preview" or (mode == "auto" and decision.action == "PREVIEW"):
                preview = self._build_preview_locked(session)
                return {
                    "session_id": session.session_id,
                    "mode": "preview",
                    "refresh": decision.to_dict(),
                    "preview": preview,
                    "ranking": preview["ranking"],
                    "assembly": preview["assembly"],
                    "session": self.fragment_store.view(session),
                }

            return {
                "session_id": session.session_id,
                "mode": "waiting",
                "refresh": decision.to_dict(),
                "commit": None,
                "ranking": [],
                "assembly": None,
                "session": self.fragment_store.view(session),
            }

    # Convenience aliases.
    commit_fragment_session = refresh_fragment_session
    assemble_fragment_session = refresh_fragment_session
    complete_fragment_session = refresh_fragment_session
    preview_fragment_ranking = refresh_fragment_session

    # Additional vocabulary aliases for callers/tests built around the same
    # session lifecycle.  All resolve to the single locked implementation.
    create_fragment_upload = create_fragment_session
    create_fragment_plan = create_fragment_session
    open_fragment_session = create_fragment_session
    ingest_fragment = upload_fragment
    receive_fragment = upload_fragment
    add_batch_fragment = upload_fragment
    submit_fragment_upload = upload_fragment
    post_fragment = upload_fragment
    get_fragment_status = get_fragment_session
    fragment_session_status = get_fragment_session
    get_fragment_session_view = get_fragment_session
    assemble_fragments = refresh_fragment_session
    commit_fragment_upload = refresh_fragment_session
    finalize_fragment_session = refresh_fragment_session
    refresh_ranking = refresh_fragment_session
    preview_ranking = refresh_fragment_session
    list_fragment_sessions_view = list_fragment_sessions
    process_fragment = upload_fragment
    submit_fragment_samples = upload_fragment
    ingest_fragment_batch = upload_fragment

    def _assembly_dict_from_session(self, session: Any) -> dict[str, Any]:
        assembly = self.fragment_store.assemble(session)
        return self._assembly_dict(assembly)

    def _finalize_session_locked(self, session: Any) -> dict[str, Any]:
        """Assemble the canonical set and run the whole-batch pipeline once."""
        active_policy = self.ledger.get_active_policy()
        self.fragment_store.assert_live(session, active_policy)
        assembly = self.fragment_store.assemble(session)
        if not assembly.pairs:
            raise ValueError(f"fragment session {session.session_id} has no candidate pairs")

        cfg = session.config
        batch_payload: dict[str, Any] = {
            "batch_id": session.session_id,
            "policy_version": session.policy_version,
            "batch_size": cfg.batch_size,
            "pad_to_batch": cfg.pad_to_batch,
            "pairs": list(assembly.pairs),
        }
        if cfg.window_start_ms is not None:
            batch_payload["window_start_ms"] = cfg.window_start_ms
        if cfg.window_end_ms is not None:
            batch_payload["window_end_ms"] = cfg.window_end_ms
        if cfg.late_grace_ms is not None:
            batch_payload["late_grace_ms"] = cfg.late_grace_ms
        batch_payload["payload_digest"] = digest_assembled_batch(
            session.session_id, session.policy_version, cfg.batch_size, assembly.pairs
        )

        # The decisive parity guarantee: identical code path, identical payload
        # semantics to a one-shot POST /api/v1/gear/batches submission.
        commit_response, artifacts = self._execute_batch(batch_payload)
        ranking_entries = ranking_from_normalized(
            artifacts.norm_full,
            commit_response["weights"],
            provisional=False,
        )
        ranking_rows = [entry.to_dict() for entry in ranking_entries]
        # Release full normalized artifacts before retaining the committed
        # receipt/ranking so peak memory stays at the whole-batch level.
        del artifacts, ranking_entries
        assembly_dict = self._assembly_dict(assembly)
        self.fragment_store.mark_committed(
            session,
            commit_result=commit_response,
            ranking=ranking_rows,
        )
        # Pair payloads are released by mark_committed; retain the assembly
        # summary so later resend/refresh responses still report slot stats.
        session.assembly_summary = assembly_dict
        return {
            "commit": commit_response,
            "ranking": ranking_rows,
            "assembly": assembly_dict,
        }

    def _session_assembly_summary(self, session: Any) -> dict[str, Any]:
        if session.assembly_summary is not None:
            return dict(session.assembly_summary)
        return self._assembly_dict_from_session(session)

    def _build_preview_locked(self, session: Any) -> dict[str, Any]:
        """Read-only provisional ranking from received fragments at the latest
        stable checkpoint weights.  Never touches the ledger or step counters."""
        assembly = self.fragment_store.assemble(session)
        active_policy = self.ledger.get_active_policy()
        ckpt = self.ledger.get_latest_checkpoint(session.policy_version)
        norm_cfg = self._norm_config(session.policy_version)
        ranking = build_pair_ranking(
            assembly.pairs,
            ckpt.weights,
            norm_cfg,
            active_policy=active_policy,
            provisional=True,
        )
        preview = {
            "provisional": True,
            "weights": list(ckpt.weights),
            "weights_source": "latest_unfrozen_checkpoint",
            "checkpoint_id": ckpt.checkpoint_id,
            "step": ckpt.step,
            "ranking": [entry.to_dict() for entry in ranking],
            "assembly": self._assembly_dict(assembly),
            "counts": {
                "assembled_pairs": len(assembly.pairs),
                "total_records": assembly.total_records,
                "empty_slots": list(assembly.empty_slots),
                "missing_slots": list(assembly.missing_slots),
                "duplicate_pairs_skipped": assembly.duplicate_pairs_skipped,
            },
            "note": "provisional partial refresh; committed weights remain unchanged until all slots arrive",
        }
        self.fragment_store.store_preview(session, preview)
        return preview

    def rank_pairs(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Score an arbitrary pair list with current checkpoint weights and
        return the deterministic fine ranking (shared parity reference)."""
        raw_items = payload.get("pairs") or payload.get("samples")
        if not isinstance(raw_items, list) or not raw_items:
            raise ValueError("pairs must be a non-empty list")
        active_policy = self.ledger.get_active_policy()
        requested = str(payload.get("policy_version") or active_policy.policy_version)
        if requested != active_policy.policy_version:
            raise StalePolicyError(
                f"requested policy {requested} does not match active {active_policy.policy_version}"
            )
        pairs = [
            item if isinstance(item, GearCandidatePair) else parse_candidate_pair(item, default_policy=requested)
            for item in raw_items
        ]
        ckpt = self.ledger.get_latest_checkpoint(requested)
        norm_cfg = self._norm_config(requested)
        weights = payload.get("weights")
        if weights is not None:
            weights = tuple(float(w) for w in weights)
        else:
            weights = ckpt.weights
        ranking = build_pair_ranking(pairs, weights, norm_cfg, active_policy=active_policy)
        return {
            "policy_version": requested,
            "weights": list(weights),
            "ranking": [entry.to_dict() for entry in ranking],
            "count": len(ranking),
        }

    def rollback_policy(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Roll back to a prior ranking policy version and freeze superseded artifacts.

        All outstanding fragment sessions and provisional queries are
        invalidated atomically with the ledger rollback so they cannot observe
        a mixed policy state.
        """
        target = str(payload.get("target_version", "")).strip()
        if not target:
            raise ValueError("target_version is required")
        expected_revision = payload.get("expected_revision")
        if expected_revision is not None:
            expected_revision = int(expected_revision)
        reason = str(payload.get("reason", "api_rollback"))
        with self._session_lock:
            rb = self.ledger.rollback_policy(target, expected_revision=expected_revision, reason=reason)
            invalidated = self.fragment_store.invalidate_all(
                reason=f"policy_rollback->{target}@{rb.new_revision}",
                policy_version=target,
            )
        return {"rollback": asdict(rb), "fragment_sessions_invalidated": invalidated}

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
