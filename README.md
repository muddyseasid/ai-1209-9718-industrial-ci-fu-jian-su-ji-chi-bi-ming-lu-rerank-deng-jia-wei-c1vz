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

## Quick Start

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src python3 -m servo_ratio_rank.cli demo
PYTHONPATH=src python3 -m servo_ratio_rank.cli bench --items 1500 --batch-size 50
PYTHONPATH=src python3 -m servo_ratio_rank.cli fault-replay
PYTHONPATH=src python3 -m servo_ratio_rank.cli serve --host 0.0.0.0 --port 8000
```

## HTTP Endpoints

- `GET /healthz`
- `GET /routes`
- `GET /api/v1/gear/state`
- `POST /api/v1/gear/batches`
- `POST /api/v1/gear/policies/rollback`
- `GET /api/v1/gear/audit`
