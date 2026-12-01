"""Reuse the historical course weights across alternative forecast models."""
import json

import numpy as np
import pandas as pd

from market_price.blend import REGIONS
from market_price.models import fit_tree
from rewrite_lab.certify import write_json

from .boosting_study import _fit_cat
from .features import CONTEXT_FEATURES
from .metric_fit import historical_weights
from .study import _frame, paired_experiment_cli, prediction_inputs, write_predictions
from .tune import HOLDOUT_DATES, LEVELS, TUNE_DATES
from .window_risk import compare_paired_forecasts

BASE = "weighted60"
BASES = (BASE, "weighted_zones", "weighted_cat")
BLENDS = {
    "weighted_zone_average": (BASE, "weighted_zones"),
    "weighted_tree_average": (BASE, "weighted_cat"),
    "weighted_all_average": BASES,
}
NAMES = (*BASES, *BLENDS)


def predict_many(train, target, names, threads):
    boundary = train["day"].max() - pd.Timedelta(days=59)
    frame = train[train["day"].ge(boundary)]
    weights = historical_weights(frame)
    active = {member for name in names for member in BLENDS.get(name, (name,))}
    trees = {}
    if BASE in active:
        model = fit_tree(frame, CONTEXT_FEATURES, threads=threads, options=LEVELS["smooth"],
                         course_row_weights=weights)
        trees[BASE] = model.predict(target[CONTEXT_FEATURES])
    if "weighted_zones" in active:
        forecasts = np.full(len(target), np.nan)
        options = LEVELS["smooth"] | {"num_leaves": 13, "min_child_samples": 90}
        for region in REGIONS:
            train_zone = frame["region"].eq(region).to_numpy()
            test_zone = target["region"].eq(region).to_numpy()
            if test_zone.any():
                model = fit_tree(frame.loc[train_zone], CONTEXT_FEATURES, threads=threads, options=options,
                                 course_row_weights=weights[train_zone])
                forecasts[test_zone] = model.predict(target.loc[test_zone, CONTEXT_FEATURES])
        trees["weighted_zones"] = forecasts
    if "weighted_cat" in active:
        trees["weighted_cat"] = _fit_cat(frame, target, min(threads, 2),
                                          features=CONTEXT_FEATURES, sample_weight=weights)
    return {name: np.mean([trees[key] for key in BLENDS[name]], axis=0) if name in BLENDS else trees[name]
            for name in names}


def study(args):
    whole = _frame(args.train_features, args.train_context).dropna(subset=["price"])
    results = compare_paired_forecasts(whole, predict_many, BASE, NAMES,
                                       TUNE_DATES, HOLDOUT_DATES, args.threads)
    write_json(args.out, results)


def predict(args):
    choice = json.loads(args.selection.read_text(encoding="utf-8"))["chosen_by_development_loss"]
    if choice not in NAMES:
        raise ValueError("unsupported course-weighted mixture")
    past, target = prediction_inputs(args)
    write_predictions(args, target, predict_many(past, target, (choice,), args.threads)[choice], choice)


if __name__ == "__main__":
    paired_experiment_cli("net_load.metric_diversity", study, predict)
