"""Compare the historical date-subset distribution used by the training weights."""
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

BASE = "exact_block30"
SETTINGS = {
    BASE: (30, None),
    "exact_block24": (24, None),
    "exact_block20": (20, None),
    "exact_block12": (12, None),
    "sampled_full60": (None, 16384),
}
MIX = "half_local_half_full"
NAMES = (*SETTINGS, MIX)


def predict_many(train, target, names, threads):
    threshold = train["day"].max() - pd.Timedelta(days=59)
    fit = train[train["day"].ge(threshold)]
    labels = (fit["price"] + clipped_targets(fit, .01))/2
    history = fit.assign(price=labels)
    active = {key for name in names for key in ((BASE, "sampled_full60") if name == MIX else (name,))}
    weights = {}
    for name in sorted(active):
        block, draws = SETTINGS[name]
        weights[name] = historical_weights(fit, block_days=block, sample_draws=draws)
    if MIX in names:
        weights[MIX] = (weights[BASE]+weights["sampled_full60"])/2
    result = {}
    for name in names:
        model = fit_tree(history, CONTEXT_FEATURES, threads=threads, options=LEVELS["smooth"],
                         course_row_weights=weights[name])
        result[name] = model.predict(target[CONTEXT_FEATURES])
    return result


def study(args):
    frame = _frame(args.train_features, args.train_context).dropna(subset=["price"])
    result = compare_paired_forecasts(frame, predict_many, BASE, NAMES,
                                      TUNE_DATES, HOLDOUT_DATES, args.threads)
    write_json(args.out, result)


def predict(args):
    choice = json.loads(args.selection.read_text(encoding="utf-8"))["chosen_by_development_loss"]
    if choice not in NAMES:
        raise ValueError("unsupported train date-subset distribution")
    prior, target = prediction_inputs(args)
    write_predictions(args, target, predict_many(prior, target, (choice,), args.threads)[choice], choice)


if __name__ == "__main__":
    paired_experiment_cli("net_load.sampling_policy", study, predict)
