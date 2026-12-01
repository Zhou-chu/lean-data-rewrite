"""Compare schedule horizons under the proven historical date-subset weighting."""
import json

import numpy as np
import pandas as pd

from market_price.models import fit_tree
from rewrite_lab.certify import write_json

from .features import CONTEXT_FEATURES, DAY_FEATURES
from .metric_fit import historical_weights
from .study import _frame, paired_experiment_cli, prediction_inputs, write_predictions
from .tune import HOLDOUT_DATES, LEVELS, TUNE_DATES
from .window_risk import compare_paired_forecasts

BASE = "weighted60"
SPECS = {
    **{f"weighted{days}": (days, CONTEXT_FEATURES, {}) for days in (45, 60, 75, 90, 120, 180)},
    "weighted60_day": (60, DAY_FEATURES, {}),
    "weighted60_compact": (60, CONTEXT_FEATURES, {"num_leaves": 10, "min_child_samples": 240}),
    "weighted60_rich": (60, CONTEXT_FEATURES, {"num_leaves": 24, "min_child_samples": 120, "reg_lambda": 2.0}),
}
AVERAGES = {
    "short_horizon_average": ("weighted45", BASE, "weighted75"),
    "broad_horizon_average": (BASE, "weighted90", "weighted120"),
    "shape_average": (BASE, "weighted60_day"),
    "complexity_average": ("weighted60_compact", BASE, "weighted60_rich"),
}
NAMES = (*SPECS, *AVERAGES)


def predict_many(train, target, names, threads):
    members = {part for name in names for part in AVERAGES.get(name, (name,))}
    forecasts, frames, date_weights = {}, {}, {}
    newest = train["day"].max()
    for name in sorted(members):
        days, columns, options = SPECS[name]
        if days not in frames:
            fit = train[train["day"].ge(newest-pd.Timedelta(days=days-1))]
            frames[days] = fit, historical_weights(fit, cache=date_weights)
        fit, weights = frames[days]
        model = fit_tree(fit, columns, threads=threads, options=LEVELS["smooth"] | options,
                         course_row_weights=weights)
        forecasts[name] = model.predict(target[columns])
    return {name: np.mean([forecasts[k] for k in AVERAGES[name]], axis=0)
            if name in AVERAGES else forecasts[name] for name in names}


def study(args):
    frame = _frame(args.train_features, args.train_context).dropna(subset=["price"])
    results = compare_paired_forecasts(frame, predict_many, BASE, NAMES,
                                       TUNE_DATES, HOLDOUT_DATES, args.threads)
    write_json(args.out, results)


def predict(args):
    choice = json.loads(args.selection.read_text(encoding="utf-8"))["chosen_by_development_loss"]
    if choice not in NAMES:
        raise ValueError("unsupported course-loss horizon")
    past, target = prediction_inputs(args)
    write_predictions(args, target, predict_many(past, target, (choice,), args.threads)[choice], choice)


if __name__ == "__main__":
    paired_experiment_cli("net_load.metric_tune", study, predict)
