"""Compare tree regularization on the same date-aware objective and historical targets."""
import json

import numpy as np
import pandas as pd

from market_price.models import fit_tree
from rewrite_lab.certify import write_json

from .bid_auxiliary import clipped_targets
from .features import CONTEXT_FEATURES
from .metric_fit import historical_weights
from .study import _frame, paired_experiment_cli, prediction_inputs, write_predictions
from .tune import HOLDOUT_DATES, LEVELS, TUNE_DATES
from .window_risk import compare_paired_forecasts

BASE = "standard"
TREES = {
    BASE: {},
    "bagged_19": {"random_state": 19, "subsample": .85, "subsample_freq": 1,
                  "colsample_bytree": .88, "reg_lambda": 1.5},
    "bagged_47": {"random_state": 47, "subsample": .85, "subsample_freq": 1,
                  "colsample_bytree": .88, "reg_lambda": 1.5},
    "random_thresholds": {"extra_trees": True, "random_state": 31, "reg_lambda": 1.0},
    "regularized_compact": {"num_leaves": 12, "min_child_samples": 210, "reg_lambda": 2.0},
}
COMBINATIONS = {
    "bagged_average": ("bagged_19", "bagged_47"),
    "standard_bagged_average": (BASE, "bagged_19", "bagged_47"),
    "standard_threshold_average": (BASE, "random_thresholds"),
    "standard_compact_average": (BASE, "regularized_compact"),
    "structural_median": (BASE, "random_thresholds", "regularized_compact"),
}
NAMES = (BASE, "random_thresholds", "regularized_compact", *COMBINATIONS)


def predict_many(train, target, names, threads):
    options = {item for name in names for item in COMBINATIONS.get(name, (name,))}
    boundary = train["day"].max()-pd.Timedelta(days=59)
    fit = train[train["day"].ge(boundary)]
    weights = historical_weights(fit)
    labels = (fit["price"]+clipped_targets(fit,.01))/2
    training = fit.assign(price=labels)
    predictions = {}
    for name in sorted(options):
        model = fit_tree(training, CONTEXT_FEATURES, threads=threads, options=LEVELS["smooth"]|TREES[name],
                         course_row_weights=weights)
        predictions[name] = model.predict(target[CONTEXT_FEATURES])
    for name in names:
        if name in COMBINATIONS:
            operation = np.median if name == "structural_median" else np.mean
            predictions[name] = operation([predictions[key] for key in COMBINATIONS[name]], axis=0)
    return {name:predictions[name] for name in names}


def study(args):
    frame = _frame(args.train_features, args.train_context).dropna(subset=["price"])
    report = compare_paired_forecasts(frame, predict_many, BASE, NAMES, TUNE_DATES, HOLDOUT_DATES, args.threads)
    write_json(args.out, report)


def predict(args):
    name = json.loads(args.selection.read_text(encoding="utf-8"))["chosen_by_development_loss"]
    if name not in NAMES:
        raise ValueError("unsupported tree regularization policy")
    past, target = prediction_inputs(args)
    values = predict_many(past, target, (name,), args.threads)[name]
    write_predictions(args, target, values, name)


if __name__ == "__main__":
    paired_experiment_cli("net_load.tree_regularization", study, predict)
