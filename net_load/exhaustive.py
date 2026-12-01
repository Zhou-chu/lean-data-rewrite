"""Enumerate every contest-sized day subset under a fixed complete window."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd

from rewrite_lab.certify import write_json

from .day_risk import daily_matrix, expected_course_score, expected_loss, expected_weights
from .deployment import ASSESSMENT, BASELINE, _predict
from .recency_study import BASE as BASE_MODE
from .study import _frame, _held
from .supply import attach_supply


def run(args):
    candidates = {BASELINE: {"family": "baseline", "variant": BASE_MODE}}
    for path in args.selection:
        if path.stem in candidates:
            raise ValueError("selection report names must be distinct")
        report = json.loads(path.read_text(encoding="utf-8"))
        candidates[path.stem] = report.get("deployed_recipe", report["chosen_recipe"])
    frame = _frame(args.train_features, args.train_context).dropna(subset=["price"])
    if any(recipe["family"]=="supply" for recipe in candidates.values()):
        if not args.supply_context:
            raise ValueError("comparison includes a model requesting supply context")
        expanded = attach_supply(_frame(args.train_features, args.train_context), args.supply_context)
        frame = expanded.dropna(subset=["price"])
    result = {}
    for date in (args.window or ASSESSMENT):
        cutoff = pd.Timestamp(date)
        training = frame[frame["day"].lt(cutoff)]
        target = _held(frame, cutoff, sample_days=None)
        actual = target["price"].to_numpy()
        energy = daily_matrix(target, actual**2)
        weights, count = expected_weights(energy, args.days)
        tallies = {}
        scores = {}
        reference = {}
        for key, recipe in candidates.items():
            prediction = _predict(training,target,recipe,args.threads)
            if not np.isfinite(prediction).all() or prediction.shape != actual.shape:
                raise ValueError("prediction must be finite and aligned with historical labels")
            err = daily_matrix(target,(actual-prediction)**2)
            tallies[key] = float(np.sum(weights*err))
            if args.verify_direct:
                direct, direct_count = expected_loss(energy, err, args.days)
                if direct_count != count or not np.isclose(tallies[key], direct, rtol=1e-12, atol=1e-12):
                    raise RuntimeError("direct and factored evaluation differ")
                reference[key] = abs(direct-tallies[key])
            if args.score:
                scores[key] = expected_course_score(energy, err, args.days)
        result[date] = {"combinations":count,"mean_loss":tallies}
        if scores:
            result[date]["mean_score"] = scores
        if reference:
            result[date]["direct_evaluation_absolute_difference"] = reference
        print(json.dumps({"date":date,**result[date]}),flush=True)
    summary = {"sampling_model": "uniform complete day subsets per origin", "assessment": result,
               "mean_loss": {key: mean(row["mean_loss"][key] for row in result.values()) for key in candidates}}
    if args.score and len(result) == 3:
        summary["weighted_score_for_ordered_proxy_weeks"] = {
            key: sum(weight*row["mean_score"][key] for weight,row in zip((.2,.3,.5), result.values()))
            for key in candidates}
    write_json(args.out, summary)


def main():
    parser = argparse.ArgumentParser(prog="python -m net_load.exhaustive")
    parser.add_argument("train_features", type=Path)
    parser.add_argument("train_context", type=Path)
    parser.add_argument("--selection", nargs="+", type=Path, required=True)
    parser.add_argument("--supply-context", type=Path)
    parser.add_argument("--window", nargs="+", help="historical 28-day origin dates in YYYY-MM-DD format")
    parser.add_argument("--score", action="store_true", help="also evaluate the nonlinear course score")
    parser.add_argument("--verify-direct", action="store_true", help="cross-check full enumeration separately for every prediction")
    parser.add_argument("--days", type=int, default=12)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.days < 1 or args.threads < 1:
        parser.error("days and threads must be positive")
    if args.window and args.window != sorted(set(args.window)):
        parser.error("explicit window dates must be unique and in chronological order")
    run(args)


if __name__ == "__main__":
    main()
