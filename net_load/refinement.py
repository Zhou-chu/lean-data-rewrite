"""Explore narrower high-performing LightGBM settings and nonnegative averaging."""
import json

import numpy as np
import pandas as pd

from market_price.models import fit_tree
from rewrite_lab.certify import write_json

from .features import CONTEXT_FEATURES, DAY_FEATURES
from .study import _frame, paired_experiment_cli, prediction_inputs, write_predictions
from .tune import LEVELS, TUNE_DATES, HOLDOUT_DATES
from .window_risk import compare_paired_forecasts

BASELINE = "ramp90_smooth"
PRIMITIVES = {
    BASELINE: (90, CONTEXT_FEATURES, {}),
    "ramp60_smooth": (60, CONTEXT_FEATURES, {}),
    "ramp75_smooth": (75, CONTEXT_FEATURES, {}),
    "ramp105_smooth": (105, CONTEXT_FEATURES, {}),
    "ramp120_smooth": (120, CONTEXT_FEATURES, {}),
    "day90_smooth": (90, DAY_FEATURES, {}),
    "ramp90_small": (90, CONTEXT_FEATURES, {"num_leaves": 10, "min_child_samples": 200}),
    "ramp90_medium": (90, CONTEXT_FEATURES, {"num_leaves": 22, "min_child_samples": 125, "reg_lambda": 2.0}),
}
for seed in (19, 31, 53):
    PRIMITIVES[f"bag90_seed{seed}"] = (90, CONTEXT_FEATURES, {
        "random_state": seed, "subsample": .85, "subsample_freq": 1,
        "colsample_bytree": .82, "reg_lambda": 2.0,
    })
ENSEMBLES = {
    "neighbor_windows": ("ramp75_smooth", BASELINE, "ramp105_smooth"),
    "broad_windows": ("ramp60_smooth", BASELINE, "ramp120_smooth"),
    "ramp_and_shape": (BASELINE, "day90_smooth"),
    "bagged_three": ("bag90_seed19", "bag90_seed31", "bag90_seed53"),
    "smooth_capacity": ("ramp90_small", BASELINE, "ramp90_medium"),
}
CANDIDATES = (*(x for x in PRIMITIVES if not x.startswith("bag90_seed")), *ENSEMBLES)


def predict_many(train, target, names, threads):
    ingredients = {item for name in names for item in ENSEMBLES.get(name, (name,))}
    result = {}
    for name in sorted(ingredients):
        days, columns, options = PRIMITIVES[name]
        boundary = train["day"].max()-pd.Timedelta(days=days-1)
        fit = train[train["day"].ge(boundary)]
        result[name] = fit_tree(fit, columns, threads=threads,
                                options=LEVELS["smooth"] | options).predict(target[columns])
    return {name: np.mean([result[x] for x in ENSEMBLES[name]], axis=0)
            if name in ENSEMBLES else result[name] for name in names}


def study(args):
    frame = _frame(args.train_features, args.train_context).dropna(subset=["price"])
    results = compare_paired_forecasts(frame, predict_many, BASELINE, CANDIDATES,
                                       TUNE_DATES, HOLDOUT_DATES, args.threads)
    write_json(args.out, results)


def predict(args):
    name = json.loads(args.selection.read_text(encoding="utf-8"))["chosen_by_development_loss"]
    if name not in CANDIDATES:
        raise ValueError("unsupported refinement")
    fit, output = prediction_inputs(args)
    write_predictions(args, output, predict_many(fit, output, (name,), args.threads)[name], name)


if __name__ == "__main__":
    paired_experiment_cli("net_load.refinement", study, predict)
