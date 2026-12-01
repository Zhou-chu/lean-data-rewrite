"""Apply covariance-moment calibration to forecast diversity under chronological replay."""
from fractions import Fraction
import json

import numpy as np
import pandas as pd

from market_price.blend import REGIONS
from market_price.models import SCALE
from rewrite_lab.certify import write_json

from . import boosting_study, recency_study
from .simplex import choose, collect, risk
from .study import _frame, _held, _metrics, paired_experiment_cli, prediction_inputs, write_predictions
from .window_risk import profile

BASELINE = "simplex_base"
STRATEGIES = {"simplex_shared": None, "simplex_independent": Fraction(0),
              "simplex_shrink": Fraction(1), "simplex_high_shrink": Fraction(4)}
NAMES = (BASELINE, "simplex_equal", *STRATEGIES)
GRID = 20
DEVELOPMENT = ("1997-03-01", "1997-05-01", "1997-07-01", "1997-09-01")
ASSESSMENT = ("1997-10-01", "1997-11-01", "1997-12-01")


def _lattice(frame, predictions):
    series = [frame["price"], *predictions]
    quantized = [tuple(round(float(value)*SCALE) for value in values) for values in series]
    return list(zip(frame["region"], *quantized))


def forecasts(train, target, names, threads):
    result = {}
    if BASELINE in names:
        result[BASELINE] = recency_study._predict(train, target, recency_study.BASE, threads)
    if all(name == BASELINE for name in names):
        return result
    cutoff = train["day"].max()+pd.Timedelta(days=1)
    boundary = cutoff-pd.Timedelta(days=28)
    inner = train[train["day"].lt(boundary)]
    calibration = train[train["day"].ge(boundary)]
    next_set = pd.concat([calibration, target], ignore_index=True)
    y0 = recency_study._predict(inner, next_set, recency_study.BASE, threads)
    y1 = recency_study._predict(inner, next_set, "half60", threads)
    y2 = boosting_study._forecasts(inner, next_set, (boosting_study.CAT,), threads)[boosting_study.CAT]
    n = len(calibration)
    rows = _lattice(calibration, (y0[:n], y1[:n], y2[:n]))
    if "simplex_equal" in names:
        result["simplex_equal"] = (y0[n:] + y1[n:] + y2[n:])/3
    summary = collect(rows)
    for name, shrink in STRATEGIES.items():
        if name not in names:
            continue
        choices = choose(rows, GRID, shrink=shrink)
        if shrink is None:
            observed = risk(summary, choices, GRID)
            if any(observed > risk(summary, dict.fromkeys(REGIONS, vertex), GRID)
                   for vertex in ((0,0), (GRID,0), (0,GRID))):
                raise RuntimeError("simplex optimum violated its calibration vertices")
        a = target["region"].map({r: k/GRID for r, (k, _) in choices.items()}).to_numpy()
        b = target["region"].map({r: l/GRID for r, (_, l) in choices.items()}).to_numpy()
        result[name] = y0[n:] + a*(y1[n:]-y0[n:]) + b*(y2[n:]-y0[n:])
    return result


def _fold(frame, date, names, threads):
    cutoff = pd.Timestamp(date)
    train = frame[frame["day"].lt(cutoff)]
    target = _held(frame, cutoff, sample_days=None)
    preds = forecasts(train, target, names, threads)
    report = profile(target, preds, BASELINE, seed=int(date.replace("-", "")))
    fixed = _held(frame, cutoff)
    keep = target["day"].isin(fixed["day"]).to_numpy()
    print(json.dumps({"date": date, "mean_loss": {k: x["mean_loss"] for k,x in report.items()}}),
          flush=True)
    return {"subsets": report, "fixed_12_days": _metrics(fixed, {k:p[keep] for k,p in preds.items()})}


def study(args):
    frame = _frame(args.train_features, args.train_context).dropna(subset=["price"])
    dev = {date: _fold(frame, date, NAMES, args.threads) for date in DEVELOPMENT}
    scores = {name: float(np.mean([v["subsets"][name]["mean_loss"] for v in dev.values()]))
              for name in NAMES}
    selected = min(scores, key=scores.__getitem__)
    print(json.dumps({"chosen_before_assessment": selected}), flush=True)
    holdout = {date: _fold(frame, date, tuple(dict.fromkeys([BASELINE, selected])), args.threads)
               for date in ASSESSMENT}
    write_json(args.out, {"chosen_by_development_loss": selected, "mean_subset_dev_loss": scores,
                          "development": dev, "assessment": holdout})


def predict(args):
    option = json.loads(args.selection.read_text(encoding="utf-8"))["chosen_by_development_loss"]
    if option not in NAMES:
        raise ValueError("unsupported simplex policy")
    train, target = prediction_inputs(args)
    out = forecasts(train, target, (option,), args.threads)[option]
    write_predictions(args, target, out, option)


if __name__ == "__main__":
    paired_experiment_cli("net_load.simplex_study", study, predict)
