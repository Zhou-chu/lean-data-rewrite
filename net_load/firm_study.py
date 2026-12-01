"""Test whether stable, issued unit availability improves the course loss."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from market_price.models import fit_tree
from rewrite_lab.certify import write_json

from .features import CONTEXT_FEATURES
from .firm_units import LEVELS, add_ramps, attach_units, export_units
from .study import _frame, prediction_inputs, write_predictions
from .tune import HOLDOUT_DATES, LEVELS as TREE_OPTIONS, TUNE_DATES
from .window_risk import compare_paired_forecasts

BASE = "ramp60_smooth"
SPECS = {
    BASE: CONTEXT_FEATURES,
    "unit_top3": CONTEXT_FEATURES + LEVELS[:3],
    "unit_top6": CONTEXT_FEATURES + LEVELS,
    "unit_top3_ramps": CONTEXT_FEATURES + LEVELS[:3] + [name+"_ramp30" for name in LEVELS[:3]],
}
BLENDS = {"unit3_equal_baseline": (BASE, "unit_top3"),
          "unit6_equal_baseline": (BASE, "unit_top6")}
NAMES = (*SPECS, *BLENDS)


def predict_many(train, target, names, threads):
    active = {p for name in names for p in BLENDS.get(name, (name,))}
    boundary = train["day"].max() - pd.Timedelta(days=59)
    fit = train[train["day"].ge(boundary)]
    prediction = {}
    for name in sorted(active):
        columns = SPECS[name]
        prediction[name] = fit_tree(
            fit, columns, threads=threads, options=TREE_OPTIONS["smooth"]
        ).predict(target[columns])
    return {name: np.mean([prediction[p] for p in BLENDS[name]], axis=0)
            if name in BLENDS else prediction[name] for name in names}


def study(args):
    load_vocabulary(args.unit_vocabulary, pd.Timestamp(TUNE_DATES[0]))
    base = _frame(args.train_features, args.train_context)
    data = add_ramps(attach_units(base, args.train_units)).dropna(subset=["price"])
    report = compare_paired_forecasts(data, predict_many, BASE, NAMES, TUNE_DATES, HOLDOUT_DATES, args.threads)
    write_json(args.out, report)


def load_vocabulary(path, first_target):
    vocabulary = json.loads(path.read_text(encoding="utf-8"))
    trained_before = pd.to_datetime(vocabulary["trained_before"], format="%Y/%m/%d %H:%M:%S")
    if trained_before > first_target:
        raise ValueError("firm-unit vocabulary requires a cutoff at or before inference")
    return vocabulary


def predict(args):
    name = json.loads(args.selection.read_text(encoding="utf-8"))["chosen_by_development_loss"]
    if name not in NAMES:
        raise ValueError("unsupported firm-capacity model")
    fit, target = prediction_inputs(args)
    if name != BASE:
        vocabulary = load_vocabulary(args.unit_vocabulary, target["day"].min())
        fit = add_ramps(attach_units(fit, args.train_units))
        with tempfile.TemporaryDirectory(prefix="firm-unit-context-") as scratch:
            cache = Path(scratch) / "issued.parquet"
            export_units(args.test_db, vocabulary, cache)
            target = add_ramps(attach_units(target, cache))
    write_predictions(args, target, predict_many(fit, target, (name,), args.threads)[name], name)


def main():
    p = argparse.ArgumentParser(prog="python -m net_load.firm_study")
    sub = p.add_subparsers(dest="action", required=True)
    for mode in ("loss-study", "predict"):
        a = sub.add_parser(mode)
        a.add_argument("train_features", type=Path)
        a.add_argument("train_context", type=Path)
        a.add_argument("--train-units", type=Path, required=True)
        a.add_argument("--unit-vocabulary", type=Path, required=True)
        a.add_argument("--threads", type=int, default=2)
        a.add_argument("--out", type=Path, required=True)
        if mode == "predict":
            a.add_argument("test_db", type=Path)
            a.add_argument("--selection", type=Path, required=True)
            a.add_argument("--test-context", type=Path)
            a.add_argument("--coherent-context", action="store_true")
            a.add_argument("--train-before")
            a.add_argument("--template", type=Path)
    args = p.parse_args()
    if args.threads < 1:
        p.error("threads must be positive")
    (study if args.action == "loss-study" else predict)(args)


if __name__ == "__main__":
    main()
