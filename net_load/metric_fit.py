"""Train against historical per-day coefficients of the actual date-subset loss."""
import json

import numpy as np
import pandas as pd

from market_price.blend import REGIONS
from market_price.models import fit_tree, squared_loss_weights
from rewrite_lab.certify import write_json

from .exhaustive import _daily, expected_weights
from .features import CONTEXT_FEATURES
from .study import _frame, paired_experiment_cli, prediction_inputs, write_predictions
from .tune import HOLDOUT_DATES, LEVELS, TUNE_DATES
from .window_risk import compare_paired_forecasts

BASE = "ramp60_smooth"
POLICIES = {BASE: 0, "subset_loss_exact": 1.0, "subset_loss_shrunk": .5}


def historical_weights(fit):
    region_day = fit.groupby(["day", "region"])["slot"].nunique().unstack().reindex(columns=REGIONS)
    complete_days = region_day.index[region_day.eq(288).all(axis=1)]
    regular = squared_loss_weights(fit).to_numpy()
    weights = np.full(len(fit), np.nan)
    for days in (complete_days[:-30], complete_days[-30:]):
        take = fit["day"].isin(days).to_numpy()
        if len(days) < 12:
            continue
        subset = fit.loc[take]
        energy = _daily(subset, subset["price"].to_numpy()**2)
        coefficients, _ = expected_weights(energy)
        multiplier = pd.DataFrame(coefficients, index=days, columns=REGIONS).stack()
        keys = pd.MultiIndex.from_frame(subset[["day", "region"]])
        weights[take] = multiplier.reindex(keys).to_numpy()
    # Blend comparable relative weight shapes for the damped version.
    assigned = np.isfinite(weights)
    if not assigned.any():
        return regular
    weights[assigned] /= np.mean(weights[assigned])
    weights[~assigned] = regular[~assigned]
    return weights / weights.mean()


def predict_many(train, target, names, threads):
    newest = train["day"].max()
    fit = train[train["day"].ge(newest - pd.Timedelta(days=59))]
    regular = squared_loss_weights(fit).to_numpy()
    analytic = historical_weights(fit) if any(POLICIES[name] for name in names) else regular
    out = {}
    for name in names:
        share = POLICIES[name]
        sample_weight = regular*(1-share)+analytic*share if share else None
        model = fit_tree(fit, CONTEXT_FEATURES, threads=threads, options=LEVELS["smooth"],
                         course_row_weights=sample_weight)
        out[name] = model.predict(target[CONTEXT_FEATURES])
    return out


def study(args):
    frame = _frame(args.train_features, args.train_context).dropna(subset=["price"])
    evaluation = compare_paired_forecasts(frame, predict_many, BASE, tuple(POLICIES),
                                          TUNE_DATES, HOLDOUT_DATES, args.threads)
    write_json(args.out, evaluation)


def predict(args):
    name = json.loads(args.selection.read_text(encoding="utf-8"))["chosen_by_development_loss"]
    if name not in POLICIES:
        raise ValueError("unsupported date-subset training weighting")
    fitting, target = prediction_inputs(args)
    write_predictions(args, target, predict_many(fitting, target, (name,), args.threads)[name], name)


if __name__ == "__main__":
    paired_experiment_cli("net_load.metric_fit", study, predict)
