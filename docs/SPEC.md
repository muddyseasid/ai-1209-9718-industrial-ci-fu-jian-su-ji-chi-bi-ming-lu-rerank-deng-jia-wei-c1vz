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
