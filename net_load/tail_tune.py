"""Control historical tail sensitivity under the date-aware training objective."""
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

BASE = "clip25_p005"
PARAMETERS = {
    "weighted60": (.005, 0),
    BASE: (.005, .25),
    "clip50_p005": (.005, .5),
    "clip75_p005": (.005, .75),
    "clip25_p0025": (.0025, .25),
    "clip25_p01": (.01, .25),
    "clip50_p01": (.01, .5),
}
MIX = "tail_average"
NAMES = (*PARAMETERS, MIX)


def predict_many(train, target, names, threads):
    active = {member for name in names for member in (
        ("weighted60", "clip50_p005", "clip25_p01") if name == MIX else (name,)
    )}
    keep = train["day"].max() - pd.Timedelta(days=59)
    fit = train[train["day"].ge(keep)]
    weights = historical_weights(fit)
    predictions, quantiles = {}, {}
    for name in sorted(active):
        cutoff, share = PARAMETERS[name]
        labels = fit["price"]
        if share:
            if cutoff not in quantiles:
                quantiles[cutoff] = clipped_targets(fit, cutoff)
            labels = (1-share)*labels + share*quantiles[cutoff]
        model = fit_tree(fit.assign(price=labels), CONTEXT_FEATURES, threads=threads,
                         options=LEVELS["smooth"], course_row_weights=weights)
        predictions[name] = model.predict(target[CONTEXT_FEATURES])
    if MIX in names:
        predictions[MIX] = np.mean([predictions[key] for key in ("weighted60", "clip50_p005", "clip25_p01")], axis=0)
    return {name: predictions[name] for name in names}


def study(args):
    frame = _frame(args.train_features, args.train_context).dropna(subset=["price"])
    result = compare_paired_forecasts(frame, predict_many, BASE, NAMES,
                                      TUNE_DATES, HOLDOUT_DATES, args.threads)
    write_json(args.out, result)


def predict(args):
    choice = json.loads(args.selection.read_text(encoding="utf-8"))["chosen_by_development_loss"]
    if choice not in NAMES:
        raise ValueError("unsupported historical tail setting")
    prior, target = prediction_inputs(args)
    write_predictions(args, target, predict_many(prior, target, (choice,), args.threads)[choice], choice)


if __name__ == "__main__":
    paired_experiment_cli("net_load.tail_tune", study, predict)
