"""Reproduce the net-load timing and forecast-loss experiments."""
import argparse
from datetime import datetime
import json
from pathlib import Path

from rewrite_lab.certify import write_json


def main():
    parser = argparse.ArgumentParser(prog="python -m net_load")
    subs = parser.add_subparsers(dest="action", required=True)
    bench = subs.add_parser("benchmark")
    bench.add_argument("sqlite", type=Path)
    bench.add_argument("--start", type=datetime.fromisoformat, required=True)
    bench.add_argument("--end", type=datetime.fromisoformat, required=True)
    bench.add_argument("--receipt", type=Path, required=True)
    bench.add_argument("--sizes", nargs="+", type=int, default=[1, 32, 256, 1024])
    bench.add_argument("--repeats", type=int, default=3)
    bench.add_argument("--scratch", type=Path)
    bench.add_argument("--out", type=Path, required=True)
    profile = subs.add_parser("profile")
    profile.add_argument("benchmark_report", type=Path)
    profile.add_argument("--out", type=Path, required=True)
    context = subs.add_parser("context")
    context.add_argument("sqlite", type=Path)
    context.add_argument("--out", type=Path, required=True)
    context.add_argument("--state-values", action="store_true")
    snapshot = subs.add_parser("append-last-day")
    snapshot.add_argument("sqlite", type=Path)
    snapshot.add_argument("--receipt", type=Path, required=True)
    snapshot.add_argument("--out", type=Path, required=True)
    snapshot.add_argument("--state-values", action="store_true")
    for name in ("loss-study", "predict"):
        action = subs.add_parser(name)
        action.add_argument("train_features", type=Path)
        action.add_argument("train_context", type=Path)
        action.add_argument("--out", type=Path, required=True)
    predict = subs.choices["predict"]
    predict.add_argument("test_db", type=Path)
    predict.add_argument("--selection", type=Path, required=True)
    predict.add_argument("--test-context", type=Path, help="exact context exported by a maintained snapshot")
    predict.add_argument("--coherent-context", action="store_true")
    predict.add_argument("--tuned", action="store_true", help="use a rolling-origin tuning selection")
    predict.add_argument("--threads", type=int, default=4)
    predict.add_argument("--train-before")
    predict.add_argument("--template", type=Path)
    args = parser.parse_args()
    if args.action == "benchmark":
        from .benchmark import run_benchmark
        report = run_benchmark(args.sqlite, args.start, args.end, args.receipt, args.sizes,
                               args.repeats, scratch=args.scratch)
        write_json(args.out, report)
        print(f"{report['source_rows']} observations; {report['transactions_per_route']} verified patches per route")
    elif args.action == "profile":
        from .benchmark import discovery_profile
        write_json(args.out, discovery_profile(json.loads(args.benchmark_report.read_text(encoding="utf-8"))))
    elif args.action == "context":
        from .features import write_context
        write_context(args.sqlite, args.out, state_values=args.state_values)
    elif args.action == "append-last-day":
        from .snapshot import append_last_day
        print(json.dumps(append_last_day(args.sqlite, args.receipt, args.out, state_values=args.state_values)))
    elif args.action == "loss-study":
        from .study import loss_study
        loss_study(args)
    else:
        if args.tuned:
            from .tune import forecast
        else:
            from .study import predict as forecast
        forecast(args)


if __name__ == "__main__":
    main()
