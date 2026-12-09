# Functional Specification

## Feature Vector Contract

Each candidate SKU in a pairwise ranking observation exposes six continuous engineering features:

1. `log_ratio_match`: logarithmic alignment against target reduction ratio (`i = 3..120`).
2. `backlash_margin`: difference between rated precision backlash ceiling and SKU nominal backlash (arcmin).
3. `torque_headroom`: normalized margin between rated output torque and peak servo load torque (Nm).
4. `inertia_match`: rotor-to-load reflected inertia ratio alignment score.
5. `efficiency_score`: stage-adjusted transmission efficiency indicator.
6. `torsional_stiffness`: normalized torsional rigidity (`Nm/arcmin`).

## Numerical Invariants

- **Five-Mode Equivalence**: Single-item sequential (`batch_size=1`), micro-batch with trailing padding (`batch_size=7`), full-batch, shuffled-order permutation, and catalog-shard split-merge must yield identical updated weights and pairwise losses within `1e-11`.
- **Shift and Scale Resilience**: Baseline offsets up to `1e12` must not degrade feature centering or shard moment merging; constant channels must fall back to `min_scale_floor` without division by zero.
- **Mask Isolation**: Padded slots (`is_padding=True`) and sentinel/non-finite spec entries must contribute zero to feature statistics, loss totals, and weight gradients. An all-padding micro-batch must leave weights and step counters unchanged.
- **Bounded Pairwise Loss**: Extreme logits (`|z| > 500`) must produce finite logistic loss and bounded gradient factors without overflow.

## Persistence and API Contract

- SQLite WAL ledger (`SERVO_DB_PATH`) with `BEGIN IMMEDIATE` write isolation.
- Idempotent `POST /api/v1/gear/batches`: identical `(batch_id, payload_digest)` returns `200` with `deduplicated=True`; conflicting digest or stale `expected_revision` or frozen `policy_version` returns `409`.
- `POST /api/v1/gear/policies/rollback`: validates `expected_revision`, freezes superseded batches/checkpoints, restores target policy version, and returns frozen counts.
- `GET /api/v1/gear/state`, `GET /api/v1/gear/audit`, `GET /healthz`, `GET /routes`; unknown paths return `404`.

## Fragment Reassembly Contract

A logical paired-selection set may be delivered as ordered slot fragments through `gear_fragment_session` (coordinator methods `create_fragment_session`, `upload_fragment`, `get_fragment_session`, `refresh_fragment_session`; HTTP routes under `/api/v1/gear/fragment-sessions`).

- **Plan and slots**: a session declares `total_fragments` slots (or is open-ended and finalized explicitly). Each upload carries `fragment_index` (0-based) and optional `fragment_id`; `pairs` may be empty (empty slot), contain `is_padding` records, or contain `null` placeholders. Slot indices define canonical assembly order independent of arrival order.
- **Whole-batch parity**: when all slots are collected (or an open session is committed), the store concatenates slots in index order, skips duplicate canonical pair keys across overlapping fragments, and the coordinator runs the unchanged `_execute_batch` pipeline once with the same window/micro-batch/normalization/gate configuration. Final weights and the deterministic ranking order must match a one-shot submission of the concatenated records within `1e-11`. Out-of-window (`future`/`expired`) samples are rejected by the same gate with identical counts.
- **Resend idempotency**: a repeated `fragment_id` or `(session_id, fragment_index)` with the same content digest returns `200` with `ack.deduplicated=true` and does not change counts, revision, weights, or ranking. Same slot with a different digest raises `FragmentSlotConflictError` (`409`).
- **System refresh timing**: `RefreshDecision.action` is one of `WAIT` (coverage/pair gate not met; no ranking), `PREVIEW` (partial set safe for a read-only provisional ranking scored at the latest unfrozen checkpoint; ledger and step counters untouched), or `COMMIT` (all slots present; the system assembles and commits automatically when `auto_commit=true`). Callers never force a partial weight update.
- **Rollback isolation**: `rollback_policy` invalidates every outstanding `OPEN/COLLECTING/READY` session in the same locked transaction boundary and returns `fragment_sessions_invalidated`. Later fragment upload or refresh raises `FragmentSessionInvalidatedError` (a `StalePolicyError`, HTTP `409`); `GET` reports `status=INVALIDATED` with the reason. Already `COMMITTED` sessions remain as historical receipts governed by the ledger freeze rules.
- **Performance and memory**: assembly is O(N), shares parsed pair objects between stored fragments and the assembled sequence, and releases fragment payloads after commit. At ~1000–1500 candidates the fragment path throughput is within measurement noise of (and in coordinator E2E may exceed) the direct batch path; tracemalloc peak stays within the same order (bench ratio gate ≤ 2.0 in the built-in replay, typically ~1.2).
- **Ranking**: `RankingEntry` rows are sorted by descending model logit `w·(pos−neg)` with canonical `(query_id, pos_sku, neg_sku, pair_id)` tie-break; ranks are dense 1..N and output order is arrival-independent.
