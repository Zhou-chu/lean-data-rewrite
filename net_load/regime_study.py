"""Use only issued net-load pressure to choose an earlier-fold blend policy."""
from fractions import Fraction
import json

import numpy as np
import pandas as pd

from market_price.blend import REGIONS, WEIGHTS
from market_price.models import lattice_rows
from rewrite_lab.certify import write_json

from . import boosting_study, refinement
from .analog_study import analogue_predictions
from .crossfit import eligible_origins
from .regional import _nearest
from .study import _frame, _held, _metrics, paired_experiment_cli, prediction_inputs, write_predictions
from .window_risk import profile

BASE = "tuned_only"
NAMES = (BASE, "diversified", "simple_average", "shared", "conditioned", "conditioned_shrunk")
CALIBRATED = frozenset(("shared", "conditioned", "conditioned_shrunk"))
GRID = 100
DEVELOPMENT = ("1997-03-01", "1997-05-01", "1997-07-01", "1997-09-01")
ASSESSMENT = ("1997-10-01", "1997-11-01", "1997-12-01")


def coefficients(windows):
    """Keep each fold's region energy before subdividing by observable regime."""
    regimes = (False, True, None)
    by_regime = {key: [Fraction(0), Fraction(0)] for key in regimes}
    for rows in windows:
        energy = dict.fromkeys(REGIONS, 0)
        cells = {(r, regime): [0, 0] for r in REGIONS for regime in regimes}
        for regime, region, actual, low, high in rows:
            energy[region] += actual*actual
            d = high-low
            cell = cells[region, regime]
            cell[0] += d*d
            cell[1] += (actual-low)*d
        for (r, regime), (a,b) in cells.items():
            if energy[r] <= 0:
                raise ValueError("a calibration fold lacks positive regional price energy")
            factor = WEIGHTS[r]/energy[r]
            by_regime[regime][0] += factor*a
            by_regime[regime][1] += factor*b
    return by_regime


def solve(windows, *, grid=GRID, shrink=Fraction(0)):
    if type(grid) is not int or grid < 1 or shrink < 0:
        raise ValueError("expected a positive grid and nonnegative shrinkage")
    coeff = coefficients(windows)
    a, b = (sum(coeff[key][i] for key in coeff) for i in range(2))
    anchor = _nearest(b/a, grid) if a else 0
    result = {}
    for value in (False, True):
        a, b = coeff[value]
        if not a:
            result[value] = anchor
            continue
        centered = (b/a + shrink*Fraction(anchor, grid))/(1+shrink)
        result[value] = _nearest(centered, grid)
    return anchor, result


def _pressure(frame):
    return frame.groupby("day")["system_scarcity"].transform("max").to_numpy()


def _labels(pressure, threshold):
    return [bool(x >= threshold) if np.isfinite(x) else None for x in pressure]


def _components(train, target, threads, *, only_base=False):
    best = refinement.predict_many(train, target, (refinement.BASELINE,), threads)[refinement.BASELINE]
    if only_base:
        return best, None
    names = boosting_study.BASELINE, boosting_study.CAT
    trees = boosting_study._forecasts(train, target, names, threads)
    analogous = analogue_predictions(train, target, (30,))[30]
    diverse = .5*trees[names[0]]+.25*trees[names[1]]+.25*analogous
    return best, diverse


class EarlierFolds:
    def __init__(self, whole, threads):
        self.whole = whole
        self.threads = threads
        self.cache = {}

    def predict_at(self, origin, target):
        if origin not in self.cache:
            fitting = self.whole[self.whole["day"].lt(origin)]
            self.cache[origin] = _components(fitting, target, self.threads)
        return self.cache[origin]

    def learning_data(self, cutoff):
        cache = []
        for origin in eligible_origins(cutoff):
            prior = _held(self.whole, origin, sample_days=None)
            p, q = self.predict_at(origin, prior)
            cache.append((_pressure(prior), lattice_rows(prior["region"], prior["price"], p, q)))
        values = np.concatenate([states for states, _ in cache])
        finite = values[np.isfinite(values)]
        if not len(finite):
            raise ValueError("no observed pressure in earlier calibration folds")
        threshold = np.median(finite)
        windows = [[(regime, *row) for regime, row in zip(_labels(states, threshold), rows)]
                   for states, rows in cache]
        return threshold, windows


def _predict_set(target, components, names, past=None):
    p, q = components
    results = {BASE: p, "diversified": q, "simple_average": (p+q)/2} if q is not None else {BASE:p}
    if any(name in CALIBRATED for name in names):
        threshold, windows = past
        anchor, direct = solve(windows)
        _, shrunk = solve(windows, shrink=Fraction(1))
        regimes = _labels(_pressure(target), threshold)
        results["shared"] = p+(anchor/GRID)*(q-p)
        for name, choices in (("conditioned", direct), ("conditioned_shrunk", shrunk)):
            weights = np.asarray([choices.get(regime, anchor)/GRID for regime in regimes])
            results[name] = p+weights*(q-p)
    return {name: results[name] for name in names}


def _fold(engine, date, names):
    cutoff = pd.Timestamp(date)
    complete = _held(engine.whole, cutoff, sample_days=None)
    earlier = engine.learning_data(cutoff) if any(name in CALIBRATED for name in names) else None
    if names == (BASE,):
        fit = engine.whole[engine.whole["day"].lt(cutoff)]
        pred = _predict_set(complete, _components(fit, complete, engine.threads, only_base=True), names)
    else:
        pred = _predict_set(complete, engine.predict_at(cutoff, complete), names, earlier)
    scores = profile(complete, pred, BASE, seed=int(date.replace("-", "")))
    fixed = _held(engine.whole, cutoff)
    take = complete["day"].isin(fixed["day"]).to_numpy()
    print(json.dumps({"date":date, "mean_loss":{k:v["mean_loss"] for k,v in scores.items()}}), flush=True)
    return {"subsets":scores,"fixed_12_days":_metrics(fixed,{name:values[take] for name,values in pred.items()})}


def study(args):
    whole = _frame(args.train_features, args.train_context).dropna(subset=["price"])
    engine = EarlierFolds(whole, args.threads)
    development = {date:_fold(engine,date,NAMES) for date in DEVELOPMENT}
    averages = {name:float(np.mean([fold["subsets"][name]["mean_loss"] for fold in development.values()]))
                for name in NAMES}
    selected = min(averages, key=averages.__getitem__)
    print(json.dumps({"chosen_before_assessment": selected}), flush=True)
    results = {date:_fold(engine,date,tuple(dict.fromkeys([BASE,selected]))) for date in ASSESSMENT}
    write_json(args.out, {"chosen_by_development_loss": selected, "mean_subset_dev_loss": averages,
                          "development": development, "assessment": results})


def forecast_values(fit, target, name, threads):
    if name not in NAMES:
        raise ValueError("unsupported pressure-conditioned policy")
    early = None
    if name in CALIBRATED:
        cutoff = fit["day"].max()+pd.Timedelta(days=1)
        early = EarlierFolds(fit, threads).learning_data(cutoff)
    pred = _components(fit, target, threads, only_base=name==BASE)
    return _predict_set(target, pred, (name,), early)[name]


def predict(args):
    name = json.loads(args.selection.read_text(encoding="utf-8"))["chosen_by_development_loss"]
    fit, out = prediction_inputs(args)
    write_predictions(args, out, forecast_values(fit, out, name, args.threads), name)


if __name__ == "__main__":
    paired_experiment_cli("net_load.regime_study", study, predict)
