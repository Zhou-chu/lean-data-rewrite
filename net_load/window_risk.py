"""Compare the same course loss over many competition-sized day sets."""
import json

import numpy as np
import pandas as pd

from market_price.blend import REGIONS, WEIGHTS

from .study import _held, _metrics


def subset_risks(frame, predictions, *, draws=256, sample_days=12, seed=902):
    """Empirical distribution over day subsets, with paired draws for all models."""
    if draws < 1 or sample_days < 1:
        raise ValueError("use positive draws and subset size")
    day = frame["day"]
    region = frame["region"]
    actual = np.asarray(frame["price"], dtype="float64")

    def to_matrix(values):
        table = pd.DataFrame({"day": day.to_numpy(), "region": region.to_numpy(),
                              "value": values})
        grouped = table.groupby(["day", "region"], sort=True)["value"].sum().unstack()
        return grouped.reindex(columns=REGIONS).to_numpy()

    energy = to_matrix(actual**2)
    if len(energy) < sample_days or not np.isfinite(energy).all():
        raise ValueError("need enough dates with all five regional energies observable")
    rng = np.random.default_rng(seed)
    members = np.asarray([rng.choice(len(energy), sample_days, replace=False) for _ in range(draws)])
    denominators = energy[members].sum(axis=1)
    if np.any(denominators <= 0):
        raise ValueError("every sampled subset needs strictly positive energy for each region")
    weights = np.asarray([float(WEIGHTS[r]) for r in REGIONS])
    risks = {}
    for name, pred in predictions.items():
        a = np.asarray(pred, dtype="float64")
        if a.shape != actual.shape or not np.isfinite(a).all():
            raise ValueError("prediction must be a finite vector aligned with labels")
        numerator = to_matrix((actual-a)**2)[members].sum(axis=1)
        risks[name] = (numerator/denominators) @ weights
    return risks


def profile(frame, predictions, baseline, *, draws=256, seed=902):
    scores = subset_risks(frame, predictions, draws=draws, seed=seed)
    anchor = scores[baseline]
    output = {}
    for name, values in scores.items():
        gain = anchor-values
        output[name] = {
            "mean_loss": float(np.mean(values)),
            "mean_paired_gain": float(np.mean(gain)),
            "paired_gain_quantiles_05_50_95": [float(x) for x in np.quantile(gain, [.05, .5, .95])],
            "fraction_beating_baseline": float(np.mean(gain > 0)),
        }
    return output


def compare_validation_windows(frame, predict, baseline, names, development, assessment, threads):
    def predict_many(train, target, candidates, worker_count):
        return {key: predict(train, target, key, worker_count) for key in candidates}

    return compare_paired_forecasts(frame, predict_many, baseline, names,
                                    development, assessment, threads)


def compare_paired_forecasts(frame, predict_many, baseline, names, development, assessment, threads):
    def evaluate(dates, candidates):
        result = {}
        for date in dates:
            cutoff = pd.Timestamp(date)
            train = frame[frame["day"].lt(cutoff)]
            complete = _held(frame, cutoff, sample_days=None)
            predictions = predict_many(train, complete, candidates, threads)
            subsets = profile(complete, predictions, baseline, seed=int(date.replace("-", "")))
            fixed = _held(frame, cutoff)
            retain = complete["day"].isin(fixed["day"]).to_numpy()
            result[date] = {
                "subsets": subsets,
                "fixed_12_days": _metrics(fixed, {key: values[retain] for key, values in predictions.items()}),
            }
            print(json.dumps({"date": date, "mean_loss": {
                key: value["mean_loss"] for key, value in subsets.items()
            }}), flush=True)
        return result

    dev = evaluate(development, names)
    averages = {name: float(np.mean([fold["subsets"][name]["mean_loss"] for fold in dev.values()]))
                for name in names}
    choice = min(averages, key=averages.__getitem__)
    print(json.dumps({"chosen_before_assessment": choice}), flush=True)
    holdout = evaluate(assessment, tuple(dict.fromkeys([baseline, choice])))
    return {"chosen_by_development_loss": choice, "mean_subset_dev_loss": averages,
            "development": dev, "assessment": holdout}
