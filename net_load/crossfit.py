"""Calibrate forecasts on multiple previous out-of-time folds, then refit to the current date."""
from fractions import Fraction
import json

import numpy as np
import pandas as pd

from market_price.blend import REGIONS
from rewrite_lab.certify import write_json

from . import boosting_study, recency_study
from .simplex import choose_summaries, collect, risk
from .simplex_study import _lattice
from .study import _frame, _held, _metrics, paired_experiment_cli, prediction_inputs, write_predictions
from .window_risk import profile

BASELINE = "crossfit_base"
POLICIES = {"crossfit_shared": None, "crossfit_regional": Fraction(0),
            "crossfit_shrink": Fraction(1), "crossfit_conservative": Fraction(4)}
NAMES = (BASELINE, "crossfit_equal", *POLICIES)
GRID = 20
DEVELOPMENT = ("1997-03-01", "1997-05-01", "1997-07-01", "1997-09-01")
ASSESSMENT = ("1997-10-01", "1997-11-01", "1997-12-01")


def eligible_origins(cutoff):
    """Use three disjoint earlier windows, each ending before the forecast date."""
    month = cutoff.normalize().replace(day=1)
    return [month-pd.DateOffset(months=back) for back in (3, 2, 1)]


def components(train, target, threads):
    base = recency_study._predict(train, target, recency_study.BASE, threads)
    alternate = recency_study._predict(train, target, "half60", threads)
    diversified = boosting_study._forecasts(train, target, (boosting_study.CAT,), threads)[boosting_study.CAT]
    return base, alternate, diversified


class Evaluator:
    def __init__(self, frame, threads):
        self.frame = frame
        self.threads = threads
        self.origin_cache = {}

    def forecast(self, origin):
        if origin not in self.origin_cache:
            training = self.frame[self.frame["day"].lt(origin)]
            future = _held(self.frame, origin, sample_days=None)
            self.origin_cache[origin] = components(training, future, self.threads)
        return self.origin_cache[origin]

    def summarized_history(self, cutoff):
        return [collect(_lattice(_held(self.frame, earlier, sample_days=None), self.forecast(earlier)))
                for earlier in eligible_origins(cutoff)]


def mix(target, parts, names, summaries):
    base, alternative, diversified = parts
    predictions = {}
    if BASELINE in names:
        predictions[BASELINE] = base
    if "crossfit_equal" in names:
        predictions["crossfit_equal"] = (base+alternative+diversified)/3
    for name in names:
        if name not in POLICIES:
            continue
        choices = choose_summaries(summaries, GRID, shrink=POLICIES[name])
        if name == "crossfit_shared":
            objective = sum(risk(s, choices, GRID) for s in summaries)
            if any(objective > sum(risk(s, dict.fromkeys(REGIONS, vertex), GRID) for s in summaries)
                   for vertex in ((0,0), (GRID,0), (0,GRID))):
                raise RuntimeError("pooled simplex optimum violated its calibration vertices")
        a = target["region"].map({r:k/GRID for r,(k,_) in choices.items()}).to_numpy()
        b = target["region"].map({r:l/GRID for r,(_,l) in choices.items()}).to_numpy()
        predictions[name] = base+a*(alternative-base)+b*(diversified-base)
    return predictions


def _fold(engine, date, names):
    cutoff = pd.Timestamp(date)
    target = _held(engine.frame, cutoff, sample_days=None)
    histories = engine.summarized_history(cutoff) if any(name in POLICIES for name in names) else []
    if names == (BASELINE,):
        fit = engine.frame[engine.frame["day"].lt(cutoff)]
        predictions = {BASELINE: recency_study._predict(fit, target, recency_study.BASE, engine.threads)}
    else:
        predictions = mix(target, engine.forecast(cutoff), names, histories)
    stats = profile(target, predictions, BASELINE, seed=int(date.replace("-", "")))
    fixed = _held(engine.frame, cutoff)
    retain = target["day"].isin(fixed["day"]).to_numpy()
    print(json.dumps({"date": date, "mean_loss": {k:v["mean_loss"] for k,v in stats.items()},
                      "prior_origins": [str(x.date()) for x in eligible_origins(cutoff)]}), flush=True)
    return {"subsets": stats, "fixed_12_days": _metrics(fixed, {k:p[retain] for k,p in predictions.items()})}


def study(args):
    frame = _frame(args.train_features, args.train_context).dropna(subset=["price"])
    engine = Evaluator(frame, args.threads)
    dev = {date:_fold(engine, date, NAMES) for date in DEVELOPMENT}
    average = {name:float(np.mean([f["subsets"][name]["mean_loss"] for f in dev.values()])) for name in NAMES}
    chosen = min(average, key=average.__getitem__)
    print(json.dumps({"chosen_before_assessment": chosen}), flush=True)
    holdout = {date:_fold(engine, date, tuple(dict.fromkeys([BASELINE, chosen]))) for date in ASSESSMENT}
    write_json(args.out, {"chosen_by_development_loss": chosen, "mean_subset_dev_loss": average,
                          "development": dev, "assessment": holdout})


def forecast_values(train, target, name, threads):
    if name == BASELINE:
        return recency_study._predict(train, target, recency_study.BASE, threads)
    if name not in NAMES:
        raise ValueError("unsupported crossfit policy")
    cutoff = train["day"].max()+pd.Timedelta(days=1)
    history = Evaluator(train, threads).summarized_history(cutoff) if name in POLICIES else []
    return mix(target, components(train, target, threads), (name,), history)[name]


def forecast(args):
    name = json.loads(args.selection.read_text(encoding="utf-8"))["chosen_by_development_loss"]
    train, output = prediction_inputs(args)
    write_predictions(args, output, forecast_values(train, output, name, args.threads), name)


if __name__ == "__main__":
    paired_experiment_cli("net_load.crossfit", study, forecast)
