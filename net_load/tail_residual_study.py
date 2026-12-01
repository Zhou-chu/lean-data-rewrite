"""Test whether historical tail residuals contain additional forecastable signal."""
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

BASE = "strong_clip"
FRACTIONS = {"restore25": .25, "restore50": .5, "restore100": 1.0, "leading_region50": .5}
NAMES = (BASE, *FRACTIONS)


def predict_many(train, target, names, threads):
    boundary = train["day"].max()-pd.Timedelta(days=59)
    fit = train[train["day"].ge(boundary)]
    weights = historical_weights(fit)
    regularized = (fit["price"]+clipped_targets(fit,.01))/2
    omitted = fit["price"]-regularized
    model = fit_tree(fit.assign(price=regularized), CONTEXT_FEATURES, threads=threads,
                     options=LEVELS["smooth"], course_row_weights=weights)
    anchor = model.predict(target[CONTEXT_FEATURES])
    forecasts = {BASE:anchor}
    if any(name in FRACTIONS for name in names):
        options = {"n_estimators":160, "num_leaves":8, "min_child_samples":250, "reg_lambda":8.0}
        tails = fit_tree(fit.assign(price=omitted), CONTEXT_FEATURES, threads=threads, options=options,
                         course_row_weights=weights).predict(target[CONTEXT_FEATURES])
        contribution = (omitted**2*weights).groupby(fit["region"]).sum()
        leading_region = target["region"].eq(contribution.idxmax()).to_numpy()
        for name in names:
            if name in FRACTIONS:
                add = np.where(leading_region, tails, 0) if name == "leading_region50" else tails
                forecasts[name] = anchor+FRACTIONS[name]*add
    return {name:forecasts[name] for name in names}


def study(args):
    frame = _frame(args.train_features, args.train_context).dropna(subset=["price"])
    report = compare_paired_forecasts(frame, predict_many, BASE, NAMES, TUNE_DATES, HOLDOUT_DATES, args.threads)
    write_json(args.out, report)


def predict(args):
    choice = json.loads(args.selection.read_text(encoding="utf-8"))["chosen_by_development_loss"]
    if choice not in NAMES:
        raise ValueError("unsupported model for historical tail residuals")
    past, target = prediction_inputs(args)
    values = predict_many(past, target, (choice,), args.threads)[choice]
    write_predictions(args, target, values, choice)


if __name__ == "__main__":
    paired_experiment_cli("net_load.tail_residual_study", study, predict)
