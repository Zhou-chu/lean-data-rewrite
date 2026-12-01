"""Build features, run a chronological backtest, or write competition-format CSV."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from rewrite_lab.certify import write_json

from .benchmark import compare
from .blend import REGIONS
from .data import KEYS, LOAD, extract, read_features, write_features
from .dispatch import choose
from .models import CalendarMean, evaluate, fit_tree, lattice_rows, predictions


def _train(args):
    frame = read_features(args.train) if args.train.suffix.lower() == ".parquet" else extract(
        args.train, labels=True, threads=args.threads
    )
    if args.train_before:
        frame = frame[frame["day"] < pd.Timestamp(args.train_before)]
    total_rows = len(frame)
    missing_labels = int(frame["price"].isna().sum())
    labeled = frame.dropna(subset=["price"]).sort_values(["time", "region"])
    if labeled.empty or not np.isfinite(labeled["price"]).all():
        raise ValueError("expected nonempty finite training labels")
    return labeled, {"rows": total_rows, "missing_labels": missing_labels}


def _fit_and_calibrate(frame, end, args):
    low_end = end - pd.Timedelta(days=args.cal_days)
    fit = frame[frame["day"] < low_end]
    calibration = frame[frame["day"].ge(low_end) & frame["day"].lt(end)]
    if fit.empty or calibration.empty:
        raise ValueError("chronological intervals must contain fitting and calibration data")
    calendar = CalendarMean().fit(fit)
    tree = fit_tree(fit, threads=args.threads)
    p0, p1 = predictions(tree, calendar, calibration)
    rows = lattice_rows(calibration["region"], calibration["price"], p0, p1)
    decision = choose(rows, args.grid, args.receipt)
    return fit, calibration, calendar, tree, rows, decision


def _backtest(args, frame, quality):
    end = pd.Timestamp(args.holdout_start)
    fit, cal, calendar, tree, rows, decision = _fit_and_calibrate(frame, end, args)
    held = frame[
        frame["day"].ge(end) & frame["day"].lt(end + pd.Timedelta(days=args.holdout_days))
    ]
    if args.sample_days:
        days = held.groupby("day", sort=True).size()
        complete = days[days == len(REGIONS) * 288].index
        if len(complete) < args.sample_days:
            raise ValueError("holdout has too few complete days")
        rng = np.random.default_rng(42)
        sampled = complete[rng.choice(len(complete), args.sample_days, replace=False)]
        held = held[held["day"].isin(sampled)]
    if held.empty:
        raise ValueError("holdout is empty")
    a, b = predictions(tree, calendar, held)
    load_tree = fit_tree(fit, LOAD, threads=args.threads)
    alpha = decision.k / decision.grid
    metrics = {
        name: evaluate(held["region"], held["price"], prediction)
        for name, prediction in {
            "calendar_mean": a, "load_tree": load_tree.predict(held[LOAD]),
            "capacity_tree": b, "blend": a + alpha * (b - a),
        }.items()
    }
    report = {
        "data": quality, "fit_rows": len(fit), "calibration_rows": len(cal),
        "holdout_rows": len(held), "fit_last_day": fit["day"].max().strftime("%Y-%m-%d"),
        "calibration_last_day": cal["day"].max().strftime("%Y-%m-%d"),
        "holdout_days": sorted(held["day"].dt.strftime("%Y-%m-%d").unique().tolist()),
        "decision": asdict(decision), "metrics": metrics,
    }
    if args.benchmark:
        report["calibration_benchmark"] = compare(rows, args.grid, receipt_path=args.receipt)
    write_json(args.out, report)
    print(json.dumps({
        "route": decision.route, "alpha": alpha,
        "scores": {name: result["score"] for name, result in metrics.items()},
        "report": str(args.out),
    }))


def _forecast(args, frame):
    testing = extract(args.test, threads=args.threads)
    if testing["day"].min() <= frame["day"].max():
        raise ValueError("test overlaps the latest training day; set --train-before for historical tests")
    if args.expected_days and testing["day"].nunique() != args.expected_days:
        raise ValueError(f"test must contain exactly {args.expected_days} days")
    if not testing.groupby(["day", "region"]).size().unstack().reindex(columns=REGIONS).eq(288).all().all():
        raise ValueError("test needs all 288 five-minute keys per day and region")
    end = frame["day"].max() + pd.Timedelta(days=1)
    *_, decision = _fit_and_calibrate(frame, end, args)
    solo = CalendarMean().fit(frame)
    tree = fit_tree(frame, threads=args.threads)
    low, high = predictions(tree, solo, testing)
    out = testing[KEYS].copy()
    out["price"] = low + (decision.k / decision.grid) * (high - low)
    if not np.isfinite(out["price"]).all():
        raise ValueError("generated non-finite predictions")
    if args.template:
        template = pd.read_csv(args.template, usecols=KEYS)
        output = template.merge(out, on=KEYS, how="left", validate="one_to_one")
        if len(output) != len(out) or output["price"].isna().any():
            raise ValueError("template keys differ from the test set")
        out = output
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out[[*KEYS, "price"]].to_csv(args.out, index=False, float_format="%.8f")
    print(json.dumps({"route": decision.route, "alpha": decision.k / decision.grid, "rows": len(out)}))


def main():
    parser = argparse.ArgumentParser(prog="python -m market_price")
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("features")
    prep.add_argument("db", type=Path)
    prep.add_argument("--labels", action="store_true")
    prep.add_argument("--threads", type=int, default=4)
    prep.add_argument("--memory-limit", default="2GB")
    prep.add_argument("--out", required=True, type=Path)
    back = sub.add_parser("backtest")
    forecast = sub.add_parser("forecast")
    for command in (back, forecast):
        command.add_argument("train", type=Path)
        command.add_argument("--train-before", help="exclusive date cutoff, YYYY-MM-DD")
        command.add_argument("--threads", type=int, default=4)
        command.add_argument("--cal-days", type=int, default=28)
        command.add_argument("--grid", type=int, default=100)
        command.add_argument("--receipt", type=Path)
        command.add_argument("--out", type=Path, required=True)
    back.add_argument("--holdout-start", required=True)
    back.add_argument("--holdout-days", type=int, default=28)
    back.add_argument("--sample-days", type=int, default=0, help="sample from complete holdout days")
    back.add_argument("--benchmark", action="store_true")
    forecast.add_argument("test", type=Path)
    forecast.add_argument("--template", type=Path)
    forecast.add_argument("--expected-days", type=int, default=12)
    args = parser.parse_args()
    if args.action == "features":
        start = perf_counter()
        frame = extract(args.db, labels=args.labels, memory_limit=args.memory_limit, threads=args.threads)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_features(frame, args.out)
        print(json.dumps({
            "feature_rows": len(frame), "joined_generation_rows": int(frame["gen_rows"].sum()),
            "missing_firm": int(frame["firm_capacity"].isna().sum()),
            "missing_renewable": int(frame["wind_proxy"].isna().sum()),
            "missing_prices": int(frame["price"].isna().sum()) if args.labels else None,
            "elapsed_seconds": round(perf_counter() - start, 3),
        }))
        return
    if args.cal_days < 1 or args.grid < 1 or args.threads < 1:
        parser.error("--cal-days, --grid and --threads must be positive")
    if args.action == "backtest" and (args.holdout_days < 1 or args.sample_days < 0):
        parser.error("--holdout-days must be positive and --sample-days nonnegative")
    frame, quality = _train(args)
    if args.action == "backtest":
        _backtest(args, frame, quality)
    else:
        _forecast(args, frame)


if __name__ == "__main__":
    main()
