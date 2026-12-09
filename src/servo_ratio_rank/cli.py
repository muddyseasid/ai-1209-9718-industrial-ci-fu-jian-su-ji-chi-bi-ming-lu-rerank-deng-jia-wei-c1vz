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
