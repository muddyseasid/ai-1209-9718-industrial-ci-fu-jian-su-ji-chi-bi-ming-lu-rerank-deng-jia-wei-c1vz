"""Fragment session store: idempotent slot ingestion, canonical assembly,
system-driven refresh decisions, and order-independent fine ranking."""

from __future__ import annotations

import hashlib
import math
import struct
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from typing import Any, Sequence

from servo_ratio_rank.backlash_pad_norm.contracts import NormPolicyConfig
from servo_ratio_rank.backlash_pad_norm.service import (
    compute_shard_moments,
    normalize_gear_pairs,
)
from servo_ratio_rank.catalog_shard_red.contracts import ShardReductionConfig
from servo_ratio_rank.catalog_shard_red.service import reduce_shard_pairwise
from servo_ratio_rank.gear_fragment_session.contracts import (
    ACTION_COMMIT,
    ACTION_PREVIEW,
    ACTION_WAIT,
    AssemblyResult,
    FragmentAck,
    FragmentAssemblyConfig,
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
from servo_ratio_rank.gear_query_batch.contracts import GearCandidatePair
from servo_ratio_rank.gear_query_batch.service import make_padding_pair, parse_candidate_pair
from servo_ratio_rank.reducer_ckpt_wal.contracts import PolicySnapshot, StalePolicyError
from servo_ratio_rank.reducer_ckpt_wal.service import compute_payload_digest


def _now_ms() -> int:
    return int(time.time() * 1000)


def _coerce_pair(item: Any, policy_version: str, slot_hint: int, ts_hint: int) -> GearCandidatePair:
    """Convert one fragment record (dict / pair / None empty slot) to a pair."""
    if isinstance(item, GearCandidatePair):
        return item
    if item is None:
        # An explicit null place-holder is an inert empty slot, never a sample.
        return make_padding_pair(
            slot_index=slot_hint,
            policy_version=policy_version,
            timestamp_ms=ts_hint,
            catalog_shard="shard-fragment-empty",
        )
    if isinstance(item, dict):
        return parse_candidate_pair(item, default_policy=policy_version)
    raise ValueError("fragment pair record must be a mapping, GearCandidatePair, or null")


def fragment_content_digest(
    session_id: str,
    fragment_index: int,
    fragment_id: str,
    raw_pairs: Any,
) -> str:
    """Canonical digest binding a fragment's slot identity to its payload."""
    return compute_payload_digest(
        {
            "session_id": session_id,
            "fragment_index": fragment_index,
            "fragment_id": fragment_id,
            "pairs": raw_pairs,
        }
    )


def pair_canonical_fingerprint(pair: GearCandidatePair) -> list[Any]:
    """Compact JSON-safe fingerprint of one pair's identity and features."""
    return [
        pair.pair_id,
        pair.query_id,
        pair.pos_sku,
        pair.neg_sku,
        pair.catalog_shard,
        int(pair.timestamp_ms),
        pair.policy_version,
        [float(v) for v in pair.pos_features],
        [float(v) for v in pair.neg_features],
        float(pair.gear_ratio),
        float(pair.nominal_torque_nm),
        float(pair.nominal_backlash_arcmin),
        float(pair.pair_weight),
        1 if pair.is_padding else 0,
    ]


def _hash_string(hash_obj: Any, value: str) -> None:
    encoded = str(value).encode("utf-8")
    hash_obj.update(struct.pack("<I", len(encoded)))
    hash_obj.update(encoded)


def _hash_pair(hash_obj: Any, pair: GearCandidatePair) -> None:
    """Stream one pair into the digest with length framing (no large strings)."""
    for value in (
        pair.pair_id,
        pair.query_id,
        pair.pos_sku,
        pair.neg_sku,
        pair.catalog_shard,
        pair.policy_version,
    ):
        _hash_string(hash_obj, value)
    hash_obj.update(struct.pack("<q", int(pair.timestamp_ms)))
    hash_obj.update(struct.pack("<d", float(pair.gear_ratio)))
    hash_obj.update(struct.pack("<d", float(pair.nominal_torque_nm)))
    hash_obj.update(struct.pack("<d", float(pair.nominal_backlash_arcmin)))
    hash_obj.update(struct.pack("<d", float(pair.pair_weight)))
    for vec in (pair.pos_features, pair.neg_features):
        hash_obj.update(struct.pack("<I", len(vec)))
        for value in vec:
            hash_obj.update(struct.pack("<d", float(value)))
    hash_obj.update(b"\x01" if pair.is_padding else b"\x00")


def digest_parsed_fragment(
    session_id: str,
    fragment_index: int,
    fragment_id: str,
    pairs: Sequence[GearCandidatePair],
) -> str:
    """Fast streaming deterministic digest over an already-parsed fragment."""
    digest = hashlib.sha256()
    _hash_string(digest, session_id)
    digest.update(struct.pack("<i", int(fragment_index)))
    _hash_string(digest, fragment_id)
    digest.update(struct.pack("<I", len(pairs)))
    for pair in pairs:
        _hash_pair(digest, pair)
    return digest.hexdigest()


def digest_assembled_batch(
    session_id: str,
    policy_version: str,
    batch_size: int,
    pairs: Sequence[GearCandidatePair],
) -> str:
    """Deterministic streaming digest for the canonical assembled batch commit."""
    digest = hashlib.sha256()
    _hash_string(digest, session_id)
    _hash_string(digest, policy_version)
    digest.update(struct.pack("<i", int(batch_size)))
    digest.update(struct.pack("<I", len(pairs)))
    for pair in pairs:
        _hash_pair(digest, pair)
    return digest.hexdigest()


@dataclass
class FragmentSession:
    """Mutable in-memory assembly session (guarded by FragmentSessionStore lock)."""

    session_id: str
    policy_version: str
    created_revision: int
    config: FragmentAssemblyConfig
    created_ms: int
    updated_ms: int
    fragments: dict[int, ReceivedFragment] = field(default_factory=dict)
    fragment_id_index: dict[str, int] = field(default_factory=dict)
    status: str = SESSION_OPEN
    arrival_seq: int = 0
    decision_seq: int = 0
    invalidated_reason: str | None = None
    committed_batch_id: str | None = None
    commit_result: dict[str, Any] | None = None
    ranking: tuple[dict[str, Any], ...] | None = None
    preview: dict[str, Any] | None = None
    assembly_summary: dict[str, Any] | None = None
    create_deduplicated: bool = False

    # ---- derived state -------------------------------------------------

    def received_slots(self) -> int:
        return len(self.fragments)

    def total_slots(self) -> int | None:
        return self.config.total_fragments

    def missing_slots(self) -> tuple[int, ...]:
        total = self.config.total_fragments
        if total is None:
            return ()
        return tuple(i for i in range(total) if i not in self.fragments)

    def unique_record_count(self) -> int:
        return sum(frag.valid_pair_count for frag in self.fragments.values())

    def is_complete(self) -> bool:
        total = self.config.total_fragments
        return total is not None and all(i in self.fragments for i in range(total))


class FragmentSessionStore:
    """Thread-safe registry of fragment assembly sessions.

    The store owns only assembly state.  Ranking execution and WAL commits are
    orchestrated by ``ServoRankCoordinator`` so the assembled complete set goes
    through the exact same pipeline as a one-shot whole-batch submission.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._sessions: dict[str, FragmentSession] = {}

    # ---- session lifecycle ---------------------------------------------

    def create_session(
        self,
        *,
        session_id: str | None,
        policy_version: str,
        created_revision: int,
        config: FragmentAssemblyConfig,
        now_ms: int | None = None,
    ) -> FragmentSession:
        sid = str(session_id or "").strip() or f"FS-{uuid.uuid4().hex[:12]}"
        if not sid:
            raise ValueError("session_id must be non-empty")
        ts = now_ms or _now_ms()
        with self._lock:
            existing = self._sessions.get(sid)
            if existing is not None:
                # Idempotent create: a retried open call returns the same plan.
                existing.create_deduplicated = True
                return existing
            session = FragmentSession(
                session_id=sid,
                policy_version=policy_version,
                created_revision=int(created_revision),
                config=config,
                created_ms=ts,
                updated_ms=ts,
            )
            self._sessions[sid] = session
            return session

    def get_session(self, session_id: str) -> FragmentSession:
        with self._lock:
            session = self._sessions.get(str(session_id))
            if session is None:
                raise FragmentSessionNotFoundError(f"unknown fragment session {session_id}")
            return session

    def list_session_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._sessions))

    def discard_session(self, session_id: str) -> bool:
        """Drop a session (used by benchmarks and tests to bound memory)."""
        with self._lock:
            return self._sessions.pop(str(session_id), None) is not None

    def invalidate_all(self, reason: str, policy_version: str | None = None) -> int:
        """Immediately invalidate every outstanding (uncommitted) session."""
        count = 0
        ts = _now_ms()
        with self._lock:
            for session in self._sessions.values():
                if session.status in (SESSION_OPEN, SESSION_COLLECTING, SESSION_READY):
                    session.status = SESSION_INVALIDATED
                    session.invalidated_reason = reason
                    session.updated_ms = ts
                    count += 1
        return count

    def invalidate_session(self, session_id: str, reason: str) -> FragmentSession:
        session = self.get_session(session_id)
        with self._lock:
            if session.status not in (SESSION_COMMITTED, SESSION_INVALIDATED):
                session.status = SESSION_INVALIDATED
                session.invalidated_reason = reason
                session.updated_ms = _now_ms()
        return session

    def assert_live(self, session: FragmentSession, active_policy: PolicySnapshot | None = None) -> None:
        """Raise ``StalePolicyError`` if the session was invalidated or its
        policy no longer matches the active ledger policy."""
        if session.status == SESSION_INVALIDATED:
            raise FragmentSessionInvalidatedError(
                f"fragment session {session.session_id} invalidated: "
                f"{session.invalidated_reason or 'policy rollback'}"
            )
        if session.status == SESSION_COMMITTED:
            return
        if active_policy is not None:
            if active_policy.frozen or not active_policy.active:
                raise StalePolicyError(f"active policy {active_policy.policy_version} is frozen/inactive")
            if active_policy.policy_version != session.policy_version:
                raise FragmentSessionInvalidatedError(
                    f"session {session.session_id} bound to {session.policy_version} "
                    f"but active policy is {active_policy.policy_version}"
                )

    # ---- fragment ingestion -------------------------------------------

    def add_fragment(
        self,
        session_id: str,
        *,
        raw_pairs: Any,
        fragment_index: int | None = None,
        fragment_id: str | None = None,
        digest: str | None = None,
        total_fragments: int | None = None,
        now_ms: int | None = None,
    ) -> tuple[FragmentSession, FragmentAck]:
        session = self.get_session(session_id)
        ts = now_ms or _now_ms()
        with self._lock:
            self.assert_live(session)

            if total_fragments is not None:
                self._update_plan_size(session, int(total_fragments))

            # Resolve the slot index before parsing so empty/null records get
            # deterministic padding slot ids.
            if fragment_index is None:
                fragment_index = len(session.fragments)
            index = int(fragment_index)
            if index < 0:
                raise ValueError("fragment_index must be >= 0")
            total = session.config.total_fragments
            if total is not None and index >= total:
                raise ValueError(f"fragment_index {index} outside plan of {total} slots")

            fid = str(fragment_id).strip() if fragment_id else f"{session.session_id}#{index}"
            raw_list = raw_pairs if isinstance(raw_pairs, list) else []
            if raw_pairs is not None and not isinstance(raw_pairs, list):
                raise ValueError("fragment pairs must be a list")

            # Parse/validate the incoming records first; the resend digest is
            # then computed over the canonical parsed representation so a retry
            # of the same fragment always fingerprints identically and the
            # digest pass stays linear in the candidate count.
            ts_hint = session.config.window_end_ms or ts
            pairs = tuple(
                _coerce_pair(item, session.policy_version, slot_hint=index * 10_000 + pos, ts_hint=ts_hint)
                for pos, item in enumerate(raw_list)
            )
            content_digest = (
                str(digest).strip()
                if digest
                else digest_parsed_fragment(session.session_id, index, fid, pairs)
            )

            # Idempotent replay by fragment id ...
            known_index = session.fragment_id_index.get(fid)
            if known_index is not None:
                stored = session.fragments[known_index]
                if stored.digest != content_digest:
                    raise FragmentSlotConflictError(
                        f"fragment_id {fid} replayed with conflicting digest"
                    )
                decision = self.decide(session)
                ack = FragmentAck(
                    session_id=session.session_id,
                    fragment_index=known_index,
                    fragment_id=fid,
                    digest=content_digest,
                    accepted=True,
                    deduplicated=True,
                    received_slots=session.received_slots(),
                    total_slots=session.total_slots(),
                    complete=session.is_complete(),
                    status=session.status,
                    decision=decision,
                )
                return session, ack

            # ... and by slot index for clients that only retry the index.
            existing = session.fragments.get(index)
            if existing is not None:
                if existing.digest != content_digest or existing.fragment_id != fid:
                    raise FragmentSlotConflictError(
                        f"fragment slot {index} already received with different content"
                    )
                decision = self.decide(session)
                ack = FragmentAck(
                    session_id=session.session_id,
                    fragment_index=index,
                    fragment_id=fid,
                    digest=content_digest,
                    accepted=True,
                    deduplicated=True,
                    received_slots=session.received_slots(),
                    total_slots=session.total_slots(),
                    complete=session.is_complete(),
                    status=session.status,
                    decision=decision,
                )
                return session, ack

            valid_count = sum(1 for p in pairs if not p.is_padding)
            session.arrival_seq += 1
            fragment = ReceivedFragment(
                fragment_index=index,
                fragment_id=fid,
                digest=content_digest,
                pair_records=pairs,
                raw_record_count=len(raw_list),
                valid_pair_count=valid_count,
                arrival_seq=session.arrival_seq,
                received_ms=ts,
            )
            session.fragments[index] = fragment
            session.fragment_id_index[fid] = index
            session.updated_ms = ts

            if session.is_complete():
                session.status = SESSION_READY
            elif session.status == SESSION_OPEN:
                session.status = SESSION_COLLECTING

            decision = self.decide(session)
            ack = FragmentAck(
                session_id=session.session_id,
                fragment_index=index,
                fragment_id=fid,
                digest=content_digest,
                accepted=True,
                deduplicated=False,
                received_slots=session.received_slots(),
                total_slots=session.total_slots(),
                complete=session.is_complete(),
                status=session.status,
                decision=decision,
            )
            return session, ack

    def _update_plan_size(self, session: FragmentSession, total: int) -> None:
        if total <= 0:
            raise ValueError("total_fragments must be >= 1")
        current = session.config.total_fragments
        if current is not None and total != current:
            # A plan may be extended before completion but never shrunk below
            # the highest occupied slot.
            if total < max(session.fragments.keys(), default=-1) + 1:
                raise ValueError("total_fragments cannot shrink below received slots")
            session.config = replace(session.config, total_fragments=total)
        elif current is None:
            session.config = replace(session.config, total_fragments=total)

    # ---- refresh decision (system decides) -----------------------------

    def decide(self, session: FragmentSession) -> RefreshDecision:
        """Compute the deterministic system refresh decision for a session."""
        with self._lock:
            session.decision_seq += 1
            seq = session.decision_seq
            if session.status == SESSION_INVALIDATED:
                return RefreshDecision(
                    action=ACTION_WAIT,
                    reason=f"session_invalidated:{session.invalidated_reason or 'rollback'}",
                    status=session.status,
                    received_slots=session.received_slots(),
                    total_slots=session.total_slots(),
                    coverage=0.0,
                    unique_pairs=session.unique_record_count(),
                    preview_allowed=False,
                    ready=False,
                    invalidated=True,
                    decision_seq=seq,
                )

            received = session.received_slots()
            total = session.total_slots()
            coverage = (received / total) if total else (1.0 if received else 0.0)
            unique_pairs = session.unique_record_count()
            complete = session.is_complete()

            if session.status == SESSION_COMMITTED:
                return RefreshDecision(
                    action=ACTION_COMMIT,
                    reason="session_committed",
                    status=session.status,
                    received_slots=received,
                    total_slots=total,
                    coverage=1.0,
                    unique_pairs=unique_pairs,
                    preview_allowed=True,
                    ready=True,
                    invalidated=False,
                    decision_seq=seq,
                )

            if complete:
                action = ACTION_COMMIT
                reason = "all_fragment_slots_received"
                preview_allowed = True
                ready = True
            else:
                coverage_ok = coverage >= session.config.min_preview_coverage
                pairs_ok = unique_pairs >= session.config.min_preview_pairs
                if coverage_ok and pairs_ok and received > 0:
                    action = ACTION_PREVIEW
                    reason = "partial_coverage_above_safety_gate"
                    preview_allowed = True
                    ready = False
                else:
                    action = ACTION_WAIT
                    blockers = []
                    if not coverage_ok:
                        blockers.append(
                            f"coverage {coverage:.2f} < {session.config.min_preview_coverage:.2f}"
                        )
                    if not pairs_ok:
                        blockers.append(
                            f"pairs {unique_pairs} < {session.config.min_preview_pairs}"
                        )
                    reason = "waiting_for_more_fragments:" + ",".join(blockers) if blockers else "waiting_for_fragments"
                    preview_allowed = False
                    ready = False

            return RefreshDecision(
                action=action,
                reason=reason,
                status=session.status,
                received_slots=received,
                total_slots=total,
                coverage=round(coverage, 6),
                unique_pairs=unique_pairs,
                preview_allowed=preview_allowed,
                ready=ready,
                invalidated=False,
                decision_seq=seq,
            )

    # ---- canonical assembly --------------------------------------------

    def assemble(self, session: FragmentSession) -> AssemblyResult:
        """Merge stored slots into the canonical logical whole-batch pair list.

        Slots are emitted in plan index order regardless of arrival order;
        empty slots are reported; cross-fragment duplicate canonical keys are
        counted once.  Pair objects are shared with the stored fragments (no
        feature copies), keeping assembly linear in the candidate count.
        """
        with self._lock:
            indices = tuple(sorted(session.fragments))
            ordered: list[GearCandidatePair] = []
            seen_keys: set[tuple[str, str, str, str]] = set()
            duplicates = 0
            total_records = 0
            empty_slots: list[int] = []

            for index in indices:
                fragment = session.fragments[index]
                total_records += fragment.raw_record_count
                if fragment.valid_pair_count == 0:
                    empty_slots.append(index)
                for pair in fragment.pair_records:
                    if session.config.dedup_pair_keys and not pair.is_padding:
                        key = pair.canonical_key()
                        if key in seen_keys:
                            duplicates += 1
                            continue
                        seen_keys.add(key)
                    ordered.append(pair)

            missing = session.missing_slots()
            return AssemblyResult(
                session_id=session.session_id,
                pairs=tuple(ordered),
                slot_order=indices,
                empty_slots=tuple(empty_slots),
                missing_slots=missing,
                total_records=total_records,
                duplicate_pairs_skipped=duplicates,
            )

    def mark_committed(
        self,
        session: FragmentSession,
        *,
        commit_result: dict[str, Any],
        ranking: Sequence[dict[str, Any]],
    ) -> None:
        with self._lock:
            session.status = SESSION_COMMITTED
            session.committed_batch_id = session.session_id
            session.commit_result = commit_result
            session.ranking = tuple(ranking)
            session.preview = None
            session.invalidated_reason = None
            session.updated_ms = _now_ms()
            # Release parsed fragment payloads; the committed receipt and
            # ranking rows are scalar/JSON data and resend dedup only needs
            # fragment identity + digest metadata.
            for index, fragment in list(session.fragments.items()):
                if fragment.pair_records:
                    session.fragments[index] = replace(fragment, pair_records=())

    def store_preview(self, session: FragmentSession, preview: dict[str, Any]) -> None:
        with self._lock:
            session.preview = preview
            session.updated_ms = _now_ms()

    # ---- snapshots ------------------------------------------------------

    def view(self, session: FragmentSession) -> dict[str, Any]:
        with self._lock:
            decision = self.decide(session)
            commit_receipt = None
            weights = None
            if session.commit_result is not None:
                commit_receipt = session.commit_result.get("receipt")
                weights = session.commit_result.get("weights")
            return {
                "session_id": session.session_id,
                "status": session.status,
                "policy_version": session.policy_version,
                "created_revision": session.created_revision,
                "config": {
                    "total_fragments": session.config.total_fragments,
                    "batch_size": session.config.batch_size,
                    "pad_to_batch": session.config.pad_to_batch,
                    "late_grace_ms": session.config.late_grace_ms,
                    "window_start_ms": session.config.window_start_ms,
                    "window_end_ms": session.config.window_end_ms,
                    "min_preview_coverage": session.config.min_preview_coverage,
                    "min_preview_pairs": session.config.min_preview_pairs,
                    "auto_commit": session.config.auto_commit,
                    "dedup_pair_keys": session.config.dedup_pair_keys,
                },
                "received_slots": session.received_slots(),
                "total_slots": session.total_slots(),
                "received_indices": tuple(sorted(session.fragments)),
                "missing_slots": session.missing_slots(),
                "empty_slots": tuple(
                    i for i, f in sorted(session.fragments.items()) if f.valid_pair_count == 0
                ),
                "fragment_ids": tuple(
                    session.fragments[i].fragment_id for i in sorted(session.fragments)
                ),
                "unique_pair_count": session.unique_record_count(),
                "arrival_seq": session.arrival_seq,
                "created_ms": session.created_ms,
                "updated_ms": session.updated_ms,
                "invalidated_reason": session.invalidated_reason,
                "committed_batch_id": session.committed_batch_id,
                "commit_receipt": commit_receipt,
                "commit": session.commit_result,
                "weights": list(weights) if weights is not None else None,
                "ranking": list(session.ranking or ()),
                "assembly": dict(session.assembly_summary) if session.assembly_summary else None,
                "preview": session.preview,
                "refresh_decision": decision.to_dict(),
            }


# ---------------------------------------------------------------------------
# Deterministic fine ranking
# ---------------------------------------------------------------------------

def _preference_probability(logit: float, residual_prob: float) -> float:
    """Recover P(pos preferred) = sigmoid(z) from the reducer's error prob."""
    prob = 1.0 - float(residual_prob)
    if not math.isfinite(prob):
        return 0.5
    return min(1.0, max(0.0, prob))


def ranking_from_normalized(
    normalized_pairs: Sequence[Any],
    weights: Sequence[float],
    *,
    provisional: bool = False,
) -> tuple[RankingEntry, ...]:
    """Score already-normalized pairs with ``weights`` and rank deterministically.

    The score is the same pairwise logit ``w · (pos_norm - neg_norm)`` used by
    the logistic reducer.  Sorting is by descending score with a canonical
    tie-break, so output order is independent of fragment arrival order.
    """
    dim = len(weights)
    rows: list[tuple[float, str, Any]] = []
    for pair in normalized_pairs:
        if not getattr(pair, "usable", False) or getattr(pair, "pad_mask", 0.0) == 0.0:
            continue
        delta = pair.delta_norm
        if len(delta) != dim:
            raise ValueError(f"ranking delta dimension {len(delta)} != {dim}")
        score = 0.0
        for k in range(dim):
            score += float(weights[k]) * float(delta[k])
        # Stable deterministic ordering key keeps near-ties reproducible.
        sort_key = (-score, pair.query_id, pair.pos_sku, pair.neg_sku, pair.pair_id)
        rows.append((score, sort_key, pair))
    rows.sort(key=lambda row: row[1])

    entries: list[RankingEntry] = []
    for rank, (score, _key, pair) in enumerate(rows, start=1):
        if score >= 0.0:
            prob = 1.0 / (1.0 + math.exp(-min(score, 709.0)))
        else:
            exp_pos = math.exp(max(score, -709.0))
            prob = exp_pos / (1.0 + exp_pos)
        entries.append(
            RankingEntry(
                rank=rank,
                pair_id=pair.pair_id,
                query_id=pair.query_id,
                pos_sku=pair.pos_sku,
                neg_sku=pair.neg_sku,
                catalog_shard=pair.catalog_shard,
                score=score,
                preference_prob=prob,
                gear_ratio=float(pair.gear_ratio),
                provisional=provisional,
            )
        )
    return tuple(entries)


def build_pair_ranking(
    pairs: Sequence[GearCandidatePair],
    weights: Sequence[float],
    norm_config: NormPolicyConfig | None = None,
    active_policy: PolicySnapshot | None = None,
    *,
    provisional: bool = False,
) -> tuple[RankingEntry, ...]:
    """Run the shared normalization/reduction stack and return the fine ranking.

    Used for read-only provisional previews where no committed pipeline run has
    already produced normalized pairs.  The committed final ranking reuses the
    coordinator's full-batch normalization artifacts instead.
    """
    cfg = norm_config or NormPolicyConfig()
    moments = compute_shard_moments(pairs, cfg, active_policy=active_policy)
    normalized, _stats = normalize_gear_pairs(
        pairs, cfg, precomputed_moments=moments, active_policy=active_policy
    )
    red = reduce_shard_pairwise(
        normalized,
        weights,
        ShardReductionConfig(policy_version=cfg.policy_version),
        shard_id="fragment-ranking",
        active_policy=active_policy,
    )
    norm_by_id = {p.pair_id: p for p in normalized}
    rows: list[tuple[float, tuple[Any, ...], Any]] = []
    for diag in red.pair_diagnostics:
        norm_pair = norm_by_id.get(diag.pair_id)
        if norm_pair is None:
            continue
        score = float(diag.logit)
        sort_key = (-score, diag.catalog_shard, norm_pair.query_id, norm_pair.pos_sku, norm_pair.neg_sku, diag.pair_id)
        rows.append((score, sort_key, diag))
    rows.sort(key=lambda row: row[1])

    entries: list[RankingEntry] = []
    for rank, (score, _key, diag) in enumerate(rows, start=1):
        norm_pair = norm_by_id[diag.pair_id]
        entries.append(
            RankingEntry(
                rank=rank,
                pair_id=diag.pair_id,
                query_id=norm_pair.query_id,
                pos_sku=norm_pair.pos_sku,
                neg_sku=norm_pair.neg_sku,
                catalog_shard=diag.catalog_shard,
                score=score,
                preference_prob=_preference_probability(diag.logit, diag.residual_prob),
                gear_ratio=diag.gear_ratio,
                provisional=provisional,
            )
        )
    return tuple(entries)


def ranking_order_signature(entries: Sequence[RankingEntry]) -> tuple[str, ...]:
    """Return the ordered pair-id signature used for parity comparisons."""
    return tuple(entry.pair_id for entry in entries)


def compare_rankings(
    actual: Sequence[RankingEntry],
    expected: Sequence[RankingEntry],
    *,
    score_tolerance: float = 1e-9,
) -> tuple[int, float]:
    """Compare two rankings; return (order mismatches, max score difference)."""
    actual_ids = ranking_order_signature(actual)
    expected_ids = ranking_order_signature(expected)
    mismatches = sum(1 for a, b in zip(actual_ids, expected_ids) if a != b)
    if len(actual_ids) != len(expected_ids):
        mismatches += abs(len(actual_ids) - len(expected_ids))
    score_by_id_expected = {e.pair_id: e.score for e in expected}
    max_diff = 0.0
    for entry in actual:
        if entry.pair_id in score_by_id_expected:
            max_diff = max(max_diff, abs(entry.score - score_by_id_expected[entry.pair_id]))
    return mismatches, max_diff


# ---------------------------------------------------------------------------
# Compatibility vocabulary aliases (same implementation, alternative names)
# ---------------------------------------------------------------------------

class FragmentAssembler(FragmentSessionStore):
    """Alias for :class:`FragmentSessionStore`."""


FragmentAssemblySession = FragmentSession


def decide_refresh(session: FragmentSession) -> RefreshDecision:
    """Functional wrapper around :meth:`FragmentSessionStore.decide`."""
    return FragmentSessionStore().decide(session)


def assemble_fragments(session: FragmentSession) -> AssemblyResult:
    """Functional wrapper around :meth:`FragmentSessionStore.assemble`."""
    return FragmentSessionStore().assemble(session)


def canonical_assemble(
    fragments: Sequence[ReceivedFragment],
    *,
    dedup_pair_keys: bool = True,
) -> AssemblyResult:
    """Assemble a bare sequence of stored fragments in slot-index order."""
    ordered: list[GearCandidatePair] = []
    seen_keys: set[tuple[str, str, str, str]] = set()
    duplicates = 0
    empty_slots: list[int] = []
    total_records = 0
    for fragment in sorted(fragments, key=lambda f: f.fragment_index):
        total_records += fragment.raw_record_count
        if fragment.valid_pair_count == 0:
            empty_slots.append(fragment.fragment_index)
        for pair in fragment.pair_records:
            if dedup_pair_keys and not pair.is_padding:
                key = pair.canonical_key()
                if key in seen_keys:
                    duplicates += 1
                    continue
                seen_keys.add(key)
            ordered.append(pair)
    return AssemblyResult(
        session_id="",
        pairs=tuple(ordered),
        slot_order=tuple(f.fragment_index for f in sorted(fragments, key=lambda f: f.fragment_index)),
        empty_slots=tuple(empty_slots),
        missing_slots=(),
        total_records=total_records,
        duplicate_pairs_skipped=duplicates,
    )


# Additional class vocabulary aliases.
FragmentUploadSession = FragmentSession
FragmentUploadStore = FragmentSessionStore
FragmentReassemblyStore = FragmentSessionStore
FragmentManager = FragmentSessionStore
FragmentAssemblyService = FragmentSessionStore
