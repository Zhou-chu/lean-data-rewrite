"""Loss-only rolling-origin study and regional calibration of two frozen predictors."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from market_price.blend import REGIONS
from market_price.models import fit_tree, lattice_rows
from rewrite_lab.certify import write_json

from .regional import regional_weights, risk_for_weights
from .study import BASE, FITS, _frame, _held, _metrics, prediction_inputs, write_predictions

TUNE_DATES = tuple(f"1997-{month:02d}-01" for month in range(2, 10))
HOLDOUT_DATES = ("1997-10-01", "1997-11-01", "1997-12-01")
GRID = 100
REGULARIZATION = {"regional": Fraction(0), "shrink_1": Fraction(1), "shrink_4": Fraction(4)}
LEVELS = {
    "standard": {},
    "smooth": {"n_estimators": 500, "num_leaves": 15, "min_child_samples": 160,
               "learning_rate": 0.035},
    "complex": {"n_estimators": 480, "num_leaves": 63, "min_child_samples": 100,
                "learning_rate": 0.04, "reg_lambda": 2.0},
}


def configurations():
    configs = {BASE: [BASE, None, "standard"]}
    for prefix, model in (("base", BASE), ("ramp", "ramps_full"), ("day", "day_shape_full")):
        for window in (None, 90, 180):
            for level in LEVELS:
                if prefix == "base" and window is None and level == "standard":
                    continue
                if prefix == "base" and window is not None and level != "standard":
                    continue
                if prefix != "base" and window == 180 and level == "complex":
                    continue
                configs[f"{prefix}_{window or 'all'}_{level}"] = [model, window, level]
    return configs


def _predictions(train, target, spec, threads):
    key, days, complexity = spec
    features = FITS[key][0]
    if days:
        train = train[train["day"].ge(train["day"].max() - pd.Timedelta(days=days-1))]
    return fit_tree(train, features, threads=threads, options=LEVELS[complexity]).predict(target[features])


def _fingerprint(args, configs):
    files = [(p.stat().st_size, p.stat().st_mtime_ns) for p in (args.train_features, args.train_context)]
    message = json.dumps([files, configs, LEVELS, TUNE_DATES, HOLDOUT_DATES], sort_keys=True)
    return hashlib.sha256(message.encode()).hexdigest()


def search(args, frame, configs):
    fingerprint = _fingerprint(args, configs)
    if args.checkpoint.exists():
        report = json.loads(args.checkpoint.read_text(encoding="utf-8"))
        if report.get("input_fingerprint") != fingerprint:
            raise ValueError("checkpoint belongs to different inputs or tuning configuration")
    else:
        report = {"input_fingerprint": fingerprint, "loss": {}}
    for opening in TUNE_DATES:
        cutoff = pd.Timestamp(opening)
        target = _held(frame, cutoff)
        fit = frame[frame["day"].lt(cutoff)]
        losses = report["loss"].setdefault(opening, {})
        begin = perf_counter()
        for key, spec in configs.items():
            if key in losses:
                continue
            result = _predictions(fit, target, spec, args.threads)
            losses[key] = _metrics(target, {key: result})[key]["loss"]
            write_json(args.checkpoint, report)
        best = min(losses, key=losses.__getitem__)
        print(json.dumps({"tuning_fold": opening, "candidates": len(losses),
                          "best": best, "loss": losses[best],
                          "seconds_this_invocation": round(perf_counter()-begin, 1)}), flush=True)
    return report["loss"]


def _calibration_fold(frame, cutoff, left, right, threads):
    cal_start = cutoff - pd.Timedelta(days=28)
    train = frame[frame["day"].lt(cal_start)]
    cal = frame[frame["day"].ge(cal_start) & frame["day"].lt(cutoff)]
    target = _held(frame, cutoff)
    combined = pd.concat([cal, target], ignore_index=True)
    p, q = [_predictions(train, combined, spec, threads) for spec in (left, right)]
    rows = lattice_rows(cal["region"], cal["price"], p[:len(cal)], q[:len(cal)])
    first, second = p[len(cal):], q[len(cal):]
    configurations = {}
    inspected = {}
    for name, strength in REGULARIZATION.items():
        anchor, choices = regional_weights(rows, GRID, strength)
        configurations[name] = choices
        inspected[name] = float(risk_for_weights(rows, choices, GRID))
    configurations["global"] = dict.fromkeys(REGIONS, anchor)
    inspected["global"] = float(risk_for_weights(rows, configurations["global"], GRID))
    if inspected["regional"] > inspected["global"]:
        raise RuntimeError("regional optimum violated the exact calibration inequality")
    output = {
        "first_inner": first,
        "second_inner": second,
    }
    for name, choices in configurations.items():
        alphas = target["region"].map(choices).to_numpy()/GRID
        output[name] = first + alphas*(second-first)
    return {"metrics": _metrics(target, output), "grid_choices": configurations,
            "inner_calibration": inspected, "assessment_days": target["day"].nunique()}


def go(args):
    configs = configurations()
    frame = _frame(args.train_features, args.train_context).dropna(subset=["price"])
    loss = search(args, frame, configs)
    average = {name: float(np.mean([loss[date][name] for date in TUNE_DATES])) for name in configs}
    winner = min(configs, key=average.__getitem__)
    cap = min((name for name, spec in configs.items() if spec[0] == BASE), key=average.__getitem__)
    net = min((name for name, spec in configs.items() if spec[0] != BASE), key=average.__getitem__)
    # Retain the late half of the development window as calibration-policy comparisons.
    development = {date: _calibration_fold(frame, pd.Timestamp(date), configs[cap], configs[net],
                                           args.threads) for date in TUNE_DATES[4:]}
    policies = ("global", *REGULARIZATION)
    policy_loss = {name: float(np.mean([d["metrics"][name]["loss"] for d in development.values()]))
                   for name in policies}
    policy = min(policies, key=policy_loss.__getitem__)
    independent_loss = float(np.mean([loss[date][winner] for date in TUNE_DATES[4:]]))
    deploy_blend = policy_loss[policy] < independent_loss
    print(json.dumps({"frozen_selection": {"model": winner, "pair": [cap, net], "policy": policy,
                                          "deploy_calibrated_pair": deploy_blend}}), flush=True)
    holdout = {}
    for date in HOLDOUT_DATES:
        cutoff = pd.Timestamp(date)
        fit = frame[frame["day"].lt(cutoff)]
        target = _held(frame, cutoff)
        baselines = {name: _predictions(fit, target, configs[name], args.threads)
                     for name in dict.fromkeys((BASE, winner))}
        route = _calibration_fold(frame, cutoff, configs[cap], configs[net], args.threads)
        model_metrics = _metrics(target, baselines)
        holdout[date] = {"model_metrics": model_metrics,
                         "calibration": route, "locked_deployment_loss":
                             (route["metrics"][policy]["loss"] if deploy_blend else
                              model_metrics[winner]["loss"])}
        print(json.dumps({"assessment": date, "baseline_loss":
                          holdout[date]["model_metrics"][BASE]["loss"],
                          "deployment_loss": holdout[date]["locked_deployment_loss"]}), flush=True)
    write_json(args.out, {"configs": configs, "tuning_folds": loss,
                          "average_loss": average, "chosen_model": winner, "calibration_pair": [cap, net],
                          "calibration_dev": development, "chosen_policy": policy,
                          "policy_loss": policy_loss, "deploy_calibrated_pair": deploy_blend,
                          "assessment": holdout})


def forecast_values(train, output, report, threads):
    if report.get("configs") != configurations():
        raise ValueError("forecast selection differs from the current fixed model configurations")
    if not report["deploy_calibrated_pair"]:
        key = report["chosen_model"]
        return _predictions(train, output, report["configs"][key], threads)
    end = train["day"].max() + pd.Timedelta(days=1)
    split = end - pd.Timedelta(days=28)
    fit, calibration = train[train["day"].lt(split)], train[train["day"].ge(split)]
    rows = pd.concat([calibration, output], ignore_index=True)
    left, right = [_predictions(fit, rows, report["configs"][key], threads)
                   for key in report["calibration_pair"]]
    n = len(calibration)
    lattice = lattice_rows(calibration["region"], calibration["price"], left[:n], right[:n])
    policy = report["chosen_policy"]
    anchor, choices = regional_weights(lattice, GRID, REGULARIZATION.get(policy, Fraction(0)))
    weights = (anchor / GRID if policy == "global" else
               output["region"].map(choices).to_numpy() / GRID)
    return left[n:] + weights * (right[n:] - left[n:])


def forecast(args):
    report = json.loads(args.selection.read_text(encoding="utf-8"))
    train, output = prediction_inputs(args)
    label = report["chosen_policy"] if report["deploy_calibrated_pair"] else report["chosen_model"]
    write_predictions(args, output, forecast_values(train, output, report, args.threads), label)


def main():
    parser = argparse.ArgumentParser(prog="python -m net_load.tune")
    parser.add_argument("train_features", type=Path)
    parser.add_argument("train_context", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    go(args)


if __name__ == "__main__":
    main()
