> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# servo-ratio-rank

Industrial servo planetary gearbox catalog pairwise ranking engine with order-invariant micro-batch normalization, deterministic gradient accumulation, shard drift gating, and SQLite WAL policy checkpointing.

Built strictly on the Python 3.11 standard library (`sqlite3`, `decimal`, `math`, `http.server`, `dataclasses`, `tracemalloc`, `unittest`).

## Subpackages

- `gear_query_batch`: query candidate-pair batch ingestion, timestamp window gating, and fixed micro-batch slicing.
- `backlash_pad_norm`: anchor-shifted feature moment estimation, padded negative-slot zero masking, and missing spec sentinel isolation.
- `catalog_shard_red`: canonical-key `Decimal` pairwise logistic loss and gradient reduction across catalog shards.
- `ratio_rank_accum`: deterministic unnormalized gradient accumulation, L2 norm clipping, and versioned step decay updates.
- `torque_drift_gate`: score divergence gating, anomalous catalog shard quarantine, and high-ratio long-tail preservation.
- `reducer_ckpt_wal`: SQLite WAL policy version ledger, checkpoint snapshots, idempotent commits, and optimistic lock rollback.
- `gear_parity_probe`: five-mode numerical parity verifier, adversarial fault replay, and linear scaling benchmark.
- `gear_fragment_session`: order-invariant fragmented sample-set reassembly with idempotent fragment resends, empty-slot/out-of-window handling, system-decided refresh gates (WAIT / PREVIEW / COMMIT), read-only provisional ranking, and rollback invalidation of outstanding sessions. The complete assembled set is committed through the unchanged whole-batch pipeline, so weights and ranking are exactly parity-equivalent to a one-shot submission.

## Quick Start

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src python3 -m servo_ratio_rank.cli demo
PYTHONPATH=src python3 -m servo_ratio_rank.cli bench --items 1500 --batch-size 50
PYTHONPATH=src python3 -m servo_ratio_rank.cli fault-replay
PYTHONPATH=src python3 -m servo_ratio_rank.cli fragment-replay
PYTHONPATH=src python3 -m servo_ratio_rank.cli fragment-bench --items 1500
PYTHONPATH=src python3 -m servo_ratio_rank.cli serve --host 0.0.0.0 --port 8000
```

## HTTP Endpoints

- `GET /healthz`
- `GET /routes`
- `GET /api/v1/gear/state`
- `POST /api/v1/gear/batches`
- `POST /api/v1/gear/policies/rollback`
- `GET /api/v1/gear/audit`
- `POST /api/v1/gear/rank`
- `POST /api/v1/gear/fragment-sessions` (create an assembly plan: `session_id`, `total_fragments`, window/batch/refresh-gate params)
- `GET /api/v1/gear/fragment-sessions` (list sessions)
- `GET /api/v1/gear/fragment-sessions/{session_id}` (status, system refresh decision, weights, ranking)
- `POST /api/v1/gear/fragment-sessions/{session_id}/fragments` (upload one slot; resends are deduplicated; the last slot auto-commits the canonical whole-batch result)
- `POST /api/v1/gear/fragment-sessions/{session_id}/refresh` (system-driven: `auto` chooses WAIT / gated PREVIEW / COMMIT; `mode=preview|commit`)
- `POST /api/v1/gear/fragment-sessions/{session_id}/commit` (explicit finalize)

Compatible aliases: `POST /api/v1/gear/fragments`, `/api/v1/gear/sessions[...]`, and `/api/v1/gear/batches/{batch_id}/fragments|refresh`.

### Fragment reassembly invariants

- Fragments are stored by canonical slot index; arrival order, shuffled delivery, explicitly empty slots, padding records, and out-of-window samples produce the same accepted set, weights, and ordered ranking as submitting the concatenated set once.
- A resent fragment (same `fragment_id`/slot digest) is acknowledged `deduplicated=true` and counted once; conflicting content on a known slot returns `409`.
- Partial refreshes never advance the ledger: provisional rankings are read-only scores from the latest unfrozen checkpoint; only the complete assembled set runs the training step and WAL commit (one revision).
- A policy rollback atomically invalidates every outstanding (non-committed) session; subsequent upload/refresh raises `StalePolicyError` (`409`) and `GET` reports `INVALIDATED`.
- The reassembly path is O(N) with shared pair objects and releases fragment payloads after commit; the fragment bench reports throughput and tracemalloc peak ratios against the direct whole-batch core.
