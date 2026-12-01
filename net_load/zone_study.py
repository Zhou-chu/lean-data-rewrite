"""Estimate whether independent zone models and certified mixing improve loss."""
from fractions import Fraction
import json

import numpy as np
import pandas as pd

from market_price.blend import REGIONS
from market_price.models import fit_tree, lattice_rows
from rewrite_lab.certify import write_json

from .features import DAY_FEATURES
from .regional import regional_weights
from .study import _frame, _held, _metrics, paired_experiment_cli, prediction_inputs, write_predictions
from .window_risk import profile

BASELINE = "global_recent"
POLICIES = {"shared_mix": None, "per_zone_mix": Fraction(0),
            "per_zone_shrink": Fraction(1), "hard_shrink": Fraction(4)}
CANDIDATES = (BASELINE, "zone_recent", "equal_mix", *POLICIES)
DEVELOPMENT = ("1997-03-01", "1997-05-01", "1997-07-01", "1997-09-01")
ASSESSMENT = ("1997-10-01", "1997-11-01", "1997-12-01")
GRID = 100


def _recent(frame):
    return frame[frame["day"].ge(frame["day"].max() - pd.Timedelta(days=119))]


def _predict(train, target, threads, *, per_zone=False):
    if not per_zone:
        return fit_tree(train, DAY_FEATURES, threads=threads).predict(target[DAY_FEATURES])
    forecast = np.empty(len(target))
    for zone in REGIONS:
        fit = train[train["region"].eq(zone)]
        sub = target["region"].eq(zone).to_numpy()
        if sub.any():
            forecast[sub] = fit_tree(fit, DAY_FEATURES, threads=threads).predict(
                target.loc[sub, DAY_FEATURES]
            )
    return forecast


def _forecasts(frame, target, end, names, threads):
    output = {}
    train = _recent(frame)
    if BASELINE in names or "equal_mix" in names:
        output[BASELINE] = _predict(train, target, threads)
    if "zone_recent" in names or "equal_mix" in names:
        output["zone_recent"] = _predict(train, target, threads, per_zone=True)
    if "equal_mix" in names:
        output["equal_mix"] = (output[BASELINE]+output["zone_recent"])/2
    mix = [key for key in names if key in POLICIES]
    if mix:
        split = end - pd.Timedelta(days=28)
        training = _recent(frame[frame["day"].lt(split)])
        calibration = frame[frame["day"].ge(split)]
        n = len(calibration)
        combined = pd.concat([calibration, target], ignore_index=True)
        low = _predict(training, combined, threads)
        high = _predict(training, combined, threads, per_zone=True)
        rows = lattice_rows(calibration["region"], calibration["price"], low[:n], high[:n])
        for policy in mix:
            penalty = POLICIES[policy]
            anchor, by_zone = regional_weights(rows, GRID, penalty or Fraction(0))
            weight = (anchor/GRID if penalty is None
                      else target["region"].map(by_zone).to_numpy()/GRID)
            output[policy] = low[n:] + weight*(high[n:]-low[n:])
    return {name: output[name] for name in names}


def _fold(frame, date, names, threads):
    cutoff = pd.Timestamp(date)
    fit = frame[frame["day"].lt(cutoff)]
    target = _held(frame, cutoff, sample_days=None)
    pred = _forecasts(fit, target, cutoff, names, threads)
    stats = profile(target, pred, BASELINE, seed=int(date.replace("-", "")))
    fixed = _held(frame, cutoff)
    take = target["day"].isin(fixed["day"]).to_numpy()
    print(json.dumps({"date": date, "mean_loss": {k: s["mean_loss"] for k, s in stats.items()}}),
          flush=True)
    return {"subsets": stats, "fixed_12_day_metrics": _metrics(fixed, {k: p[take] for k, p in pred.items()})}


def study(args):
    frame = _frame(args.train_features, args.train_context).dropna(subset=["price"])
    development = {date: _fold(frame, date, CANDIDATES, args.threads) for date in DEVELOPMENT}
    average = {key: float(np.mean([f["subsets"][key]["mean_loss"] for f in development.values()]))
               for key in CANDIDATES}
    winner = min(average, key=average.__getitem__)
    print(json.dumps({"chosen_before_assessment": winner}), flush=True)
    assessment = {date: _fold(frame, date, tuple(dict.fromkeys([BASELINE, winner])), args.threads)
                  for date in ASSESSMENT}
    write_json(args.out, {"chosen_by_development_loss": winner, "mean_subset_dev_loss": average,
                          "development": development, "assessment": assessment})


def forecast(args):
    option = json.loads(args.selection.read_text(encoding="utf-8"))["chosen_by_development_loss"]
    if option not in CANDIDATES:
        raise ValueError("unsupported geographic policy")
    train, output = prediction_inputs(args)
    cutoff = train["day"].max()+pd.Timedelta(days=1)
    values = _forecasts(train, output, cutoff, (option,), args.threads)[option]
    write_predictions(args, output, values, option)


if __name__ == "__main__":
    paired_experiment_cli("net_load.zone_study", study, forecast)
