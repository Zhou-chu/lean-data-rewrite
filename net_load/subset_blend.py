"""Calibrate weighted and standard histories against prior date-subset risk."""
import json

import numpy as np
import pandas as pd

from rewrite_lab.certify import write_json

from .crossfit import eligible_origins
from .day_risk import daily_matrix, expected_weights
from .metric_fit import BASE as STANDARD, predict_many as base_forecasts
from .study import _frame, _held, _metrics, paired_experiment_cli, prediction_inputs, write_predictions
from .tune import HOLDOUT_DATES, TUNE_DATES
from .window_risk import profile

BASE = "subset_loss_exact"
CALIBRATED = ("prior_subset_optimum", "prior_subset_shrunk")
NAMES = (BASE, STANDARD, "equal", *CALIBRATED)


def calibration_moments(target, p, q):
    y = target["price"].to_numpy()
    weights, _ = expected_weights(daily_matrix(target, y*y))
    gap = q-p
    return tuple(float(np.sum(weights*daily_matrix(target, term)))
                 for term in (gap*gap, (y-p)*gap))


def ratio(moments):
    scale, linear = np.sum(moments, axis=0)
    if scale <= 0:
        return 0.0
    return float(np.clip(linear/scale, 0, 1))


class BlendHistory:
    def __init__(self, frame, threads):
        self.frame = frame
        self.threads = threads
        self.pairs = {}
        self.summaries = {}

    def pair_at(self, origin, target):
        if origin not in self.pairs:
            prior = self.frame[self.frame["day"].lt(origin)]
            preds = base_forecasts(prior, target, (BASE, STANDARD), self.threads)
            self.pairs[origin] = preds[BASE], preds[STANDARD]
        return self.pairs[origin]

    def previous(self, origin):
        summaries = []
        for earlier in eligible_origins(origin):
            if earlier not in self.summaries:
                held = _held(self.frame, earlier, sample_days=None)
                self.summaries[earlier] = calibration_moments(held, *self.pair_at(earlier, held))
            summaries.append(self.summaries[earlier])
        return summaries


def make_forecasts(p, q, candidates, past):
    weights = {BASE: 0, STANDARD: 1, "equal": .5}
    if any(name in CALIBRATED for name in candidates):
        fitted = ratio(past)
        weights.update(prior_subset_optimum=fitted, prior_subset_shrunk=.5*fitted)
    return {name: p+weights[name]*(q-p) for name in candidates}, {name: weights[name] for name in candidates}


def _fold(engine, date, candidates):
    cutoff = pd.Timestamp(date)
    target = _held(engine.frame, cutoff, sample_days=None)
    earlier = engine.previous(cutoff) if any(name in CALIBRATED for name in candidates) else None
    p,q = engine.pair_at(cutoff, target)
    outputs, weights = make_forecasts(p, q, candidates, earlier)
    losses = profile(target, outputs, BASE, seed=int(date.replace("-", "")))
    fixed = _held(engine.frame, cutoff)
    choose = target["day"].isin(fixed["day"]).to_numpy()
    print(json.dumps({"origin":date,"mean_loss":{key:value["mean_loss"] for key,value in losses.items()},
                      "weights":weights}),flush=True)
    return {"subsets":losses,"weights":weights,
            "fixed_12_days":_metrics(fixed,{key:value[choose] for key,value in outputs.items()})}


def study(args):
    data = _frame(args.train_features, args.train_context).dropna(subset=["price"])
    engine = BlendHistory(data, args.threads)
    dev = {date:_fold(engine,date,NAMES) for date in TUNE_DATES}
    averages = {name:float(np.mean([x["subsets"][name]["mean_loss"] for x in dev.values()]))
                for name in NAMES}
    chosen = min(averages, key=averages.__getitem__)
    print(json.dumps({"chosen_before_assessment":chosen}),flush=True)
    confirmed = {date:_fold(engine,date,tuple(dict.fromkeys([BASE,chosen]))) for date in HOLDOUT_DATES}
    write_json(args.out,{"chosen_by_development_loss":chosen,"mean_subset_dev_loss":averages,
                         "development":dev,"assessment":confirmed})


def forecast_values(prior, target, name, threads):
    if name not in NAMES:
        raise ValueError("unsupported subset-loss blend")
    names = (BASE, STANDARD) if name in CALIBRATED or name == "equal" else (name,)
    forecasts = base_forecasts(prior,target,names,threads)
    if len(names)==1:
        return forecasts[name]
    cutoff = prior["day"].max()+pd.Timedelta(days=1)
    past = BlendHistory(prior,threads).previous(cutoff) if name in CALIBRATED else None
    result, _ = make_forecasts(forecasts[BASE], forecasts[STANDARD], (name,), past)
    return result[name]


def predict(args):
    name = json.loads(args.selection.read_text(encoding="utf-8"))["chosen_by_development_loss"]
    fitting, target = prediction_inputs(args)
    write_predictions(args,target,forecast_values(fitting,target,name,args.threads),name)


if __name__ == "__main__":
    paired_experiment_cli("net_load.subset_blend", study, predict)
