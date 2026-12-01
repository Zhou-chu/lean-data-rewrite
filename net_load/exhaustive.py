"""Enumerate every contest-sized day subset under a fixed complete window."""
import argparse
from itertools import combinations
import json
from math import comb
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd

from market_price.blend import REGIONS, WEIGHTS
from rewrite_lab.certify import write_json

from .deployment import ASSESSMENT, BASELINE, _predict
from .recency_study import BASE as BASE_MODE
from .study import _frame, _held
from .supply import attach_supply


def _summed_subsets(values, take):
    if take == 0:
        return np.zeros((1, values.shape[1]), dtype="float64")
    index = np.asarray(list(combinations(range(len(values)), take)), dtype="int64")
    return values[index].sum(axis=1)


def _checked_energy(energy, sample_days, chunk):
    energy = np.asarray(energy, dtype="float64")
    if (energy.ndim != 2 or energy.shape[1] != len(REGIONS)
            or not np.isfinite(energy).all() or (energy < 0).any()):
        raise ValueError("expected finite nonnegative day/region energy")
    if not 1 <= sample_days <= len(energy) or chunk < 1:
        raise ValueError("bad sample size or chunk")
    # Every sampled denominator is positive iff no region has sample_days or more zero-energy days.
    if ((energy == 0).sum(axis=0) >= sample_days).any():
        raise ValueError("at least one subset has zero price energy")
    return energy


def expected_loss(energy, errors, sample_days=12, *, chunk=256):
    """Direct evaluation using each subset's own regional denominator."""
    energy = _checked_energy(energy, sample_days, chunk)
    errors = np.asarray(errors, dtype="float64")
    if energy.shape != errors.shape or not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError("expected aligned finite nonnegative day/region errors")
    midpoint = len(energy)//2
    left = np.column_stack([energy[:midpoint], errors[:midpoint]])
    right = np.column_stack([energy[midpoint:], errors[midpoint:]])
    count = 0
    ratios = np.zeros(len(REGIONS))
    for take in range(max(0,sample_days-len(right)), min(len(left),sample_days)+1):
        x, y = _summed_subsets(left,take), _summed_subsets(right,sample_days-take)
        count += len(x)*len(y)
        for region in range(len(REGIONS)):
            for start in range(0,len(x),chunk):
                segment = x[start:start+chunk]
                power = segment[:,region,None] + y[None,:,region]
                error = segment[:,region+len(REGIONS),None] + y[None,:,region+len(REGIONS)]
                ratios[region] += float(np.sum(error/power))
    if count != comb(len(energy),sample_days):
        raise RuntimeError("subset enumeration lost a combination")
    return float(sum(float(WEIGHTS[r])*value/count for r,value in zip(REGIONS,ratios))), count


def _incidence(days, take):
    indices = np.asarray(list(combinations(range(days), take)), dtype="int64")
    selected = np.zeros((len(indices), days))
    selected[np.arange(len(indices))[:, None], indices] = 1
    return selected


def expected_weights(energy, sample_days=12, *, chunk=256):
    """Regional price energy supplies one reusable inverse-denominator coefficient per day."""
    energy = _checked_energy(energy, sample_days, chunk)
    midpoint = len(energy)//2
    left, right = energy[:midpoint], energy[midpoint:]
    lweight = np.zeros_like(left)
    rweight = np.zeros_like(right)
    count = 0
    for take in range(max(0, sample_days-len(right)), min(len(left), sample_days)+1):
        lselect, rselect = _incidence(len(left), take), _incidence(len(right), sample_days-take)
        x, y = lselect @ left, rselect @ right
        count += len(x)*len(y)
        for region in range(len(REGIONS)):
            lmass, rmass = np.zeros(len(x)), np.zeros(len(y))
            for start in range(0, len(x), chunk):
                stop = start + chunk
                inverse = 1.0/(x[start:stop, region, None]+y[None, :, region])
                lmass[start:stop] = inverse.sum(axis=1)
                rmass += inverse.sum(axis=0)
            lweight[:, region] += lmass @ lselect
            rweight[:, region] += rmass @ rselect
    if count != comb(len(energy), sample_days):
        raise RuntimeError("subset enumeration lost a combination")
    region_weights = np.asarray([float(WEIGHTS[region]) for region in REGIONS])
    return np.concatenate([lweight, rweight]) * (region_weights/count), count


def expected_course_score(energy, errors, sample_days=12, *, chunk=256):
    """Average the actual score transform per subset before averaging across weeks."""
    energy = _checked_energy(energy, sample_days, chunk)
    errors = np.asarray(errors, dtype="float64")
    if energy.shape != errors.shape or not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError("expected aligned finite nonnegative day/region errors")
    midpoint = len(energy)//2
    combined = np.column_stack([energy, errors])
    left, right = combined[:midpoint], combined[midpoint:]
    count = 0
    total = 0.0
    for take in range(max(0, sample_days-len(right)), min(len(left), sample_days)+1):
        x = _incidence(len(left), take) @ left
        y = _incidence(len(right), sample_days-take) @ right
        count += len(x)*len(y)
        for start in range(0, len(x), chunk):
            segment = x[start:start+chunk]
            loss = np.zeros((len(segment), len(y)))
            for col, region in enumerate(REGIONS):
                power = segment[:, col, None]+y[None, :, col]
                error = segment[:, col+len(REGIONS), None]+y[None, :, col+len(REGIONS)]
                loss += float(WEIGHTS[region]) * (error/power)
            total += float(np.sum(1/(1+np.sqrt(loss))))
    if count != comb(len(energy), sample_days):
        raise RuntimeError("subset enumeration lost a combination")
    return total/count


def _daily(target, values):
    x = pd.DataFrame({"day":target["day"].to_numpy(),"region":target["region"].to_numpy(),
                      "value":values})
    return x.groupby(["day","region"],sort=True)["value"].sum().unstack().reindex(columns=REGIONS).to_numpy()


def run(args):
    candidates = {BASELINE: {"family": "baseline", "variant": BASE_MODE}}
    for path in args.selection:
        if path.stem in candidates:
            raise ValueError("selection report names must be distinct")
        report = json.loads(path.read_text(encoding="utf-8"))
        candidates[path.stem] = report.get("deployed_recipe", report["chosen_recipe"])
    frame = _frame(args.train_features, args.train_context).dropna(subset=["price"])
    if any(recipe["family"]=="supply" for recipe in candidates.values()):
        if not args.supply_context:
            raise ValueError("comparison includes a model requesting supply context")
        expanded = attach_supply(_frame(args.train_features, args.train_context), args.supply_context)
        frame = expanded.dropna(subset=["price"])
    result = {}
    for date in (args.window or ASSESSMENT):
        cutoff = pd.Timestamp(date)
        training = frame[frame["day"].lt(cutoff)]
        target = _held(frame, cutoff, sample_days=None)
        actual = target["price"].to_numpy()
        energy = _daily(target, actual**2)
        weights, count = expected_weights(energy, args.days)
        tallies = {}
        scores = {}
        for key, recipe in candidates.items():
            prediction = _predict(training,target,recipe,args.threads)
            if not np.isfinite(prediction).all() or prediction.shape != actual.shape:
                raise ValueError("prediction must be finite and aligned with historical labels")
            err = _daily(target,(actual-prediction)**2)
            tallies[key] = float(np.sum(weights*err))
            if args.score:
                scores[key] = expected_course_score(energy, err, args.days)
        result[date] = {"combinations":count,"mean_loss":tallies}
        if scores:
            result[date]["mean_score"] = scores
        print(json.dumps({"date":date,**result[date]}),flush=True)
    summary = {"sampling_model": "uniform complete day subsets per origin", "assessment": result,
               "mean_loss": {key: mean(row["mean_loss"][key] for row in result.values()) for key in candidates}}
    if args.score and len(result) == 3:
        summary["weighted_score_for_ordered_proxy_weeks"] = {
            key: sum(weight*row["mean_score"][key] for weight,row in zip((.2,.3,.5), result.values()))
            for key in candidates}
    write_json(args.out, summary)


def main():
    parser = argparse.ArgumentParser(prog="python -m net_load.exhaustive")
    parser.add_argument("train_features", type=Path)
    parser.add_argument("train_context", type=Path)
    parser.add_argument("--selection", nargs="+", type=Path, required=True)
    parser.add_argument("--supply-context", type=Path)
    parser.add_argument("--window", nargs="+", help="historical 28-day origin dates in YYYY-MM-DD format")
    parser.add_argument("--score", action="store_true", help="also evaluate the nonlinear course score")
    parser.add_argument("--days", type=int, default=12)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.days < 1 or args.threads < 1:
        parser.error("days and threads must be positive")
    if args.window and args.window != sorted(set(args.window)):
        parser.error("explicit window dates must be unique and in chronological order")
    run(args)


if __name__ == "__main__":
    main()
