"""Stress loss under test dates spread across a longer calendar interval."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rewrite_lab.certify import write_json

from .deployment import BASELINE, _predict
from .recency_study import BASE
from .study import _frame, _held
from .window_risk import subset_risks

ORIGINS = ("1996-11-01", "1997-01-01", "1997-07-01", "1997-11-01")


def run(args):
    frame = _frame(args.train_features, args.train_context).dropna(subset=["price"])
    recipes = {BASELINE: {"family": "baseline", "variant": BASE}}
    for path in args.selection:
        specification = json.loads(path.read_text(encoding="utf-8"))
        if path.stem in recipes:
            raise ValueError("selection filenames must differ")
        recipes[path.stem] = specification["deployed_recipe"]
    windows = {}
    for date in ORIGINS:
        origin = pd.Timestamp(date)
        training = frame[frame["day"].lt(origin)]
        target = _held(frame, origin, sample_days=None, span_days=args.span)
        predictions = {key: _predict(training, target, recipe, args.threads) for key, recipe in recipes.items()}
        losses = subset_risks(target, predictions, draws=args.draws, seed=int(date.replace("-", "")))
        anchor = losses[BASELINE]
        risk = {key: {
            "mean_loss": float(value.mean()),
            "mean_score": float(np.mean(1/(1+np.sqrt(value)))),
            "loss_quantiles_05_50_95": np.quantile(value, [.05, .5, .95]).tolist(),
            "paired_fraction_beating_baseline": float(np.mean(value < anchor)),
        } for key, value in losses.items()}
        windows[date] = {"complete_dates": int(target["day"].nunique()), "outcomes": risk}
        print(json.dumps({"date": date, **windows[date]}), flush=True)
    write_json(args.out, {"days_per_subset": 12, "span_days": args.span,
                          "draws_per_origin": args.draws, "windows": windows})


def main():
    parser = argparse.ArgumentParser(prog="python -m net_load.shift_study")
    parser.add_argument("train_features", type=Path)
    parser.add_argument("train_context", type=Path)
    parser.add_argument("--selection", nargs="+", type=Path, required=True)
    parser.add_argument("--span", type=int, default=56)
    parser.add_argument("--draws", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.span < 12 or args.draws < 1 or args.threads < 1:
        parser.error("provide at least 12 calendar days and positive draws and threads")
    run(args)


if __name__ == "__main__":
    main()
