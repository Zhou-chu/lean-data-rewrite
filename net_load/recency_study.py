"""Ablate continuous historical weighting against the selected hard cutoff."""
import json

import numpy as np
import pandas as pd

from market_price.models import fit_tree
from rewrite_lab.certify import write_json

from .features import DAY_FEATURES
from .study import _frame, paired_experiment_cli, prediction_inputs, write_predictions
from .window_risk import compare_validation_windows

BASE = "hard120"
PARAMETERS = {BASE: None, "half15": 15, "half30": 30, "half60": 60, "half120": 120}
DEVELOPMENT = ("1997-03-01", "1997-05-01", "1997-07-01", "1997-09-01")
ASSESSMENT = ("1997-10-01", "1997-11-01", "1997-12-01")


def _predict(train, target, mode, threads):
    half_life = PARAMETERS[mode]
    if half_life is None:
        train = train[train["day"].ge(train["day"].max()-pd.Timedelta(days=119))]
        weights = None
    else:
        age = (train["day"].max()-train["day"]).dt.days.to_numpy()
        weights = np.exp2(-age/half_life)
    return fit_tree(train, DAY_FEATURES, threads=threads,
                    observation_weights=weights).predict(target[DAY_FEATURES])


def study(args):
    frame = _frame(args.train_features, args.train_context).dropna(subset=["price"])
    outcomes = compare_validation_windows(frame, _predict, BASE, tuple(PARAMETERS),
                                          DEVELOPMENT, ASSESSMENT, args.threads)
    write_json(args.out, outcomes)


def forecast(args):
    choice = json.loads(args.selection.read_text(encoding="utf-8"))["chosen_by_development_loss"]
    if choice not in PARAMETERS:
        raise ValueError("unsupported recency policy")
    train, output = prediction_inputs(args)
    write_predictions(args, output, _predict(train, output, choice, args.threads), choice)


if __name__ == "__main__":
    paired_experiment_cli("net_load.recency_study", study, forecast)
