# Design Overview

## Architecture

`servo_ratio_rank` processes industrial servo planetary gearbox query candidate pairs `(query_id, pos_sku, neg_sku)` through a seven-stage directed acyclic pipeline orchestrated by `ServoRankCoordinator`:

1. `gear_query_batch`: Validates candidate pair payloads, enforces `[window_start_ms - late_grace_ms, window_end_ms]` timestamp boundaries, and slices micro-batches with optional negative-slot padding.
2. `backlash_pad_norm`: Isolates missing spec sentinels (`-9999.0`, `-999.0`, `-999.9`, `1e30`, `-1e30`, non-finite values), computes mergeable anchor-shifted feature moments in `Decimal`, enforces a minimum scale floor on constant channels, and zeroes padded negative-candidate slots.
3. `catalog_shard_red`: Sorts valid pairs by canonical key `(query_id, pos_sku, neg_sku, pair_id)`, evaluates bounded pairwise logistic loss and gradient factors without floating-point overflow, and reduces unnormalized sums in high-precision `Decimal` across catalog shards.
4. `ratio_rank_accum`: Accumulates unnormalized shard/micro-batch gradient sums, normalizes once at step application, applies L2 regularization and norm clipping, and steps weights under a versioned decay schedule.
5. `torque_drift_gate`: Validates parity divergence thresholds, quarantines catalog shards exhibiting anomalous torque/backlash spikes, downweights legitimate high-ratio precision long-tail SKUs instead of dropping them, and checks active policy state.
6. `reducer_ckpt_wal`: Persists ranking policy versions, checkpoints, batch commits, and audit trails in SQLite WAL mode with `BEGIN IMMEDIATE` optimistic revision locks, payload-digest idempotency, policy rollbacks, and late-batch retraction cascades.
7. `gear_parity_probe`: Verifies equivalence across single-item, micro-batch, full-batch, permuted-order, and shard-split-merge modes, replays fault conditions, and profiles `O(N)` scaling with `tracemalloc`.
8. `gear_fragment_session`: Maintains thread-safe fragment assembly sessions. Each fragment is parsed, content-fingerprinted with a streaming SHA-256, and stored once per canonical slot/fragment id; the system `RefreshPlanner` decides `WAIT`/`PREVIEW`/`COMMIT` from slot coverage and usable-pair gates. On completion the store produces the canonical slot-ordered pair set (with cross-fragment canonical-key dedup and empty-slot reporting), and the coordinator commits it through stage 1–6 exactly as a whole batch. Provisional previews are read-only rankings at the latest checkpoint. Rollback calls `invalidate_all` under the coordinator lock so outstanding sessions fail immediately with `StalePolicyError`.

## Dependency DAG

```
gear_query_batch ──┐
                   ├──▶ backlash_pad_norm ──▶ catalog_shard_red ──▶ ratio_rank_accum ──┐
reducer_ckpt_wal ──┴───────────────────────────────┴────────────────────┴──────────────┴──▶ torque_drift_gate
                                                                                                  │
                                       gear_parity_probe ◀────────────────────────────────────────┘
```

All cross-module dependencies pass exclusively through each subpackage's public `__init__.py`, `contracts.py`, or `service.py` interfaces.

## Version Propagation and Rollback Isolation

`reducer_ckpt_wal` serves as the single authority for `policy_version` and global revision. When a policy is rolled back or a late batch is retracted:

- Superseded or dependent batch commits and checkpoints are marked `FROZEN`.
- Any subsequent normalization, reduction, accumulation, or gate evaluation carrying a mismatched or frozen `policy_version` raises `StalePolicyError`.
- Active ranking weights and step counters are restored from the latest unfrozen checkpoint.
