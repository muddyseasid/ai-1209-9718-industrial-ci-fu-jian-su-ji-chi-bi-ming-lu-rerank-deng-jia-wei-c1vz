"""Command-line interface for demo, benchmark, fault-replay, and HTTP server."""

import argparse
from dataclasses import asdict
import json
import os
from typing import Sequence

from servo_ratio_rank.coordinator import ServoRankCoordinator
from servo_ratio_rank.gear_parity_probe.service import (
    run_fault_replay,
    run_linear_scaling_bench,
)
from servo_ratio_rank.http_api import create_server


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for servo_ratio_rank CLI."""
    parser = argparse.ArgumentParser(
        prog="servo-ratio-rank",
        description="Industrial servo planetary gearbox catalog pairwise ranking engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run end-to-end synthetic ranking batch and parity check")
    demo_p.add_argument("--items", type=int, default=48)
    demo_p.add_argument("--batch-size", type=int, default=8)
    demo_p.add_argument("--db", default=":memory:")

    bench_p = sub.add_parser("bench", help="Run linear throughput and tracemalloc memory benchmark")
    bench_p.add_argument("--items", type=int, default=1500)
    bench_p.add_argument("--batch-size", type=int, default=50)
    bench_p.add_argument("--seed", type=int, default=11)

    replay_p = sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Replay numerical stability, padding isolation, and policy rollback scenarios",
    )
    replay_p.add_argument("--seed", type=int, default=19)

    frag_replay_p = sub.add_parser(
        "fragment-replay",
        aliases=["frag-replay"],
        help="Replay fragmented upload parity, resend idempotency, and rollback invalidation",
    )
    frag_replay_p.add_argument("--seed", type=int, default=23)
    frag_replay_p.add_argument("--parity-items", type=int, default=120)
    frag_replay_p.add_argument("--bench-items", type=int, default=1000)

    frag_bench_p = sub.add_parser(
        "fragment-bench",
        help="Compare fragment reassembly throughput and peak memory against whole batch",
    )
    frag_bench_p.add_argument("--items", type=int, default=1500)
    frag_bench_p.add_argument("--fragment-count", type=int, default=10)
    frag_bench_p.add_argument("--batch-size", type=int, default=50)
    frag_bench_p.add_argument("--seed", type=int, default=11)

    serve_p = sub.add_parser("serve", help="Start HTTP API server")
    serve_p.add_argument("--host", default="0.0.0.0")
    serve_p.add_argument("--port", type=int, default=8000)
    serve_p.add_argument(
        "--db",
        default=os.environ.get("SERVO_DB_PATH", "/data/servo_rank_ledger.sqlite3"),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning exit status code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        coord = ServoRankCoordinator(db_path=args.db)
        try:
            result = coord.run_demo(items=args.items, batch_size=args.batch_size)
        finally:
            coord.close()
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result["five_way_parity"]["passed"] else 1

    if args.command == "bench":
        metrics = run_linear_scaling_bench(
            items=args.items,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        print(json.dumps(asdict(metrics), indent=2, ensure_ascii=False))
        return 0

    if args.command in ("fault-replay", "fuzz"):
        report = run_fault_replay(seed=args.seed)
        print(json.dumps(asdict(report), indent=2, ensure_ascii=False))
        return 0 if report.all_passed else 1

    if args.command in ("fragment-replay", "frag-replay"):
        from servo_ratio_rank.gear_fragment_session.replay import run_fragment_assembly_replay

        report = run_fragment_assembly_replay(
            seed=args.seed,
            parity_items=args.parity_items,
            bench_items=args.bench_items,
        )
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        return 0 if report.all_passed else 1

    if args.command == "fragment-bench":
        from servo_ratio_rank.gear_fragment_session.replay import run_fragment_bench

        metrics = run_fragment_bench(
            items=args.items,
            fragment_count=args.fragment_count,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        print(json.dumps(metrics.to_dict(), indent=2, ensure_ascii=False))
        return 0 if metrics.passed else 1

    if args.command == "serve":
        coord = ServoRankCoordinator(db_path=args.db)
        server = create_server(args.host, args.port, coord)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            coord.close()
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
