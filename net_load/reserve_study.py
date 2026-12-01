"""Test operational reserve margins computed from prediction-time inputs."""
import json

import numpy as np
import pandas as pd

from market_price.blend import REGIONS
from market_price.models import fit_tree
from rewrite_lab.certify import write_json

from .bid_auxiliary import clipped_targets
from .features import CONTEXT_FEATURES
from .metric_fit import historical_weights
from .study import _frame, paired_experiment_cli, prediction_inputs, write_predictions
from .tune import HOLDOUT_DATES, LEVELS, TUNE_DATES
from .window_risk import compare_paired_forecasts

BASE = "strong_clip"
LOCAL = ["firm_minus_net", "regional_reserve_fraction"]
SYSTEM = ["system_firm_minus_net", "other_region_reserve", "lowest_area_reserve", "system_reserve_fraction"]
SPECS = {BASE: CONTEXT_FEATURES, "local_reserve": CONTEXT_FEATURES+LOCAL,
         "pooled_reserve": CONTEXT_FEATURES+LOCAL+SYSTEM}
MIX = "reserve_average"
NAMES = (*SPECS, MIX)


def add_reserve(frame):
    out = frame.copy()
    valid = out["firm_capacity"].ge(0) & np.isfinite(out["firm_capacity"]) & np.isfinite(out["net_exact"])
    firm = out["firm_capacity"].where(valid)
    reserve = firm-out["net_exact"]
    by_time = out["time"]
    count = reserve.groupby(by_time, sort=False).transform("count")
    complete = count.eq(len(REGIONS))
    system_reserve = reserve.groupby(by_time, sort=False).transform("sum", min_count=1).where(complete)
    system_firm = firm.groupby(by_time, sort=False).transform("sum", min_count=1).where(complete)
    out["firm_minus_net"] = reserve
    out["regional_reserve_fraction"] = reserve.div(firm.where(firm>0))
    out["system_firm_minus_net"] = system_reserve
    out["other_region_reserve"] = system_reserve-reserve
    out["lowest_area_reserve"] = reserve.groupby(by_time, sort=False).transform("min").where(complete)
    out["system_reserve_fraction"] = system_reserve.div(system_firm.where(system_firm>0))
    return out


def predict_many(train, target, names, threads):
    active = {part for name in names for part in ((BASE, "pooled_reserve") if name == MIX else (name,))}
    boundary = train["day"].max()-pd.Timedelta(days=59)
    fit = train[train["day"].ge(boundary)]
    weights = historical_weights(fit)
    labels = (fit["price"] + clipped_targets(fit,.01))/2
    frame = fit.assign(price=labels)
    forecasts = {}
    for name in sorted(active):
        columns = SPECS[name]
        model = fit_tree(frame, columns, threads=threads, options=LEVELS["smooth"],
                         course_row_weights=weights)
        forecasts[name] = model.predict(target[columns])
    if MIX in names:
        forecasts[MIX] = (forecasts[BASE]+forecasts["pooled_reserve"])/2
    return {name:forecasts[name] for name in names}


def study(args):
    frame = add_reserve(_frame(args.train_features, args.train_context)).dropna(subset=["price"])
    report = compare_paired_forecasts(frame, predict_many, BASE, NAMES, TUNE_DATES, HOLDOUT_DATES, args.threads)
    write_json(args.out, report)


def predict(args):
    choice = json.loads(args.selection.read_text(encoding="utf-8"))["chosen_by_development_loss"]
    if choice not in NAMES:
        raise ValueError("unsupported operational reserve model")
    past, target = prediction_inputs(args, feature_transform=add_reserve)
    values = predict_many(past, target, (choice,), args.threads)[choice]
    write_predictions(args, target, values, choice)


if __name__ == "__main__":
    paired_experiment_cli("net_load.reserve_study", study, predict)
