"""Freeze one deployment using the same course loss and date draws across studies."""
import argparse
import json
from pathlib import Path
from statistics import mean
import tempfile

import numpy as np
import pandas as pd

from rewrite_lab.certify import write_json

from . import analog_study, bid_auxiliary, boosting_study, crossfit, metric_fit, metric_tune, recency_study
from . import refinement, regime_study, scale_study, tail_tune
from . import simplex_study, supply_study, tune, zone_study
from .study import _frame, prediction_inputs, write_predictions
from .supply import attach_supply, write_supply
from .window_risk import compare_validation_windows

BASELINE = "net_shape_120d"
DEVELOPMENT = ("1997-03-01", "1997-05-01", "1997-07-01", "1997-09-01")
ASSESSMENT = ("1997-10-01", "1997-11-01", "1997-12-01")
SCHEMA = "lean-data-rewrite.loss-deployment/v1"
FILES = {
    "boosting": "boosting_loss.json",
    "zone": "zone_loss.json",
    "recency": "recency_loss.json",
    "scale": "scale_loss.json",
    "supply": "supply_loss.json",
    "tuned": "net_tuning_result.json",
    "simplex": "simplex_loss.json",
    "analog": "analog_loss.json",
    "crossfit": "crossfit_loss.json",
    "refinement": "refinement_loss.json",
    "regime": "regime_loss.json",
    "metric_fit": "metric_fit_loss.json",
    "metric_tune": "metric_tune_loss.json",
    "target_clip": "bid_aux_loss.json",
    "tail_tune": "tail_tune_loss.json",
}
BASE_BY_FAMILY = {
    "boosting": boosting_study.BASELINE, "zone": zone_study.BASELINE,
    "recency": recency_study.BASE, "scale": scale_study.BASELINE, "supply": supply_study.CONTROL,
    "simplex": simplex_study.BASELINE,
    "analog": analog_study.BASELINE,
    "crossfit": crossfit.BASELINE,
    "refinement": refinement.BASELINE,
    "regime": regime_study.BASE,
    "metric_fit": metric_fit.BASE,
    "metric_tune": metric_tune.BASE,
    "target_clip": bid_auxiliary.BASE,
    "tail_tune": tail_tune.BASE,
}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def proposal_recipes(report_dir, *, include_supply=False):
    """Consume development selections and modeling parameters only."""
    out = {BASELINE: {"family": "baseline", "variant": recency_study.BASE}}
    fields = ("configs", "chosen_model", "calibration_pair", "chosen_policy", "deploy_calibrated_pair")
    for family, filename in FILES.items():
        path = report_dir / filename
        if (family == "supply" and not include_supply) or not path.is_file():
            continue
        report = _read(path)
        if family == "tuned":
            out[family] = {"family": family, "selection": {field: report[field] for field in fields}}
        else:
            name = report["chosen_by_development_loss"]
            if family == "target_clip" and name != "proxyless_clip":
                continue
            if name != BASE_BY_FAMILY[family]:
                out[family] = {"family": family, "variant": name}
    if {"boosting", "analog"} <= out.keys():
        out["diverse_equal"] = {"family": "average", "members": [out["boosting"], out["analog"]]}
    return out


def _predict(fit, target, recipe, threads):
    family = recipe["family"]
    if family == "average":
        return np.mean([_predict(fit, target, child, threads) for child in recipe["members"]], axis=0)
    if family == "tuned":
        return tune.forecast_values(fit, target, recipe["selection"], threads)
    name = recipe["variant"]
    if family in ("baseline", "recency"):
        return recency_study._predict(fit, target, name, threads)
    if family == "boosting":
        return boosting_study._forecasts(fit, target, (name,), threads)[name]
    if family == "zone":
        end = fit["day"].max() + pd.Timedelta(days=1)
        return zone_study._forecasts(fit, target, end, (name,), threads)[name]
    if family == "scale":
        return scale_study._predict(fit, target, name, threads)
    if family == "supply":
        return supply_study._model(fit, target, name, threads)
    if family == "simplex":
        return simplex_study.forecasts(fit, target, (name,), threads)[name]
    if family == "analog":
        return analog_study.forecasts(fit, target, (name,), threads)[name]
    if family == "crossfit":
        return crossfit.forecast_values(fit, target, name, threads)
    if family == "refinement":
        return refinement.predict_many(fit, target, (name,), threads)[name]
    if family == "regime":
        return regime_study.forecast_values(fit, target, name, threads)
    if family == "metric_fit":
        return metric_fit.predict_many(fit, target, (name,), threads)[name]
    if family == "metric_tune":
        return metric_tune.predict_many(fit, target, (name,), threads)[name]
    if family == "target_clip" and name == "proxyless_clip":
        return bid_auxiliary.predict_many(fit, target, (name,), threads)[name]
    if family == "tail_tune":
        return tail_tune.predict_many(fit, target, (name,), threads)[name]
    raise ValueError(f"unsupported deployment family {family}")


def confirmed_variant(evaluation):
    chosen = evaluation["chosen_by_development_loss"]
    assessment = list(evaluation["assessment"].values())
    means = {name: mean(fold["subsets"][name]["mean_loss"] for fold in assessment)
             for name in dict.fromkeys([BASELINE, chosen])}
    deployed = chosen if means[chosen] < means[BASELINE] else BASELINE
    return deployed, means


def select(args):
    recipes = proposal_recipes(args.reports, include_supply=args.supply_context is not None)
    base = _frame(args.train_features, args.train_context)
    if "supply" in recipes:
        base = attach_supply(base, args.supply_context)
    frame = base.dropna(subset=["price"])
    active_target = None
    saved = {}

    def predict(fit, target, name, threads):
        nonlocal active_target
        if target is not active_target:
            saved.clear()
            active_target = target
        recipe = recipes[name]
        if name not in saved:
            if recipe["family"] == "average":
                saved[name] = np.mean([predict(fit, target, child["family"], threads)
                                       for child in recipe["members"]], axis=0)
            else:
                saved[name] = _predict(fit, target, recipe, threads)
        return saved[name]

    evaluation = compare_validation_windows(
        frame, predict,
        BASELINE, tuple(recipes), DEVELOPMENT, ASSESSMENT, args.threads,
    )
    chosen = evaluation["chosen_by_development_loss"]
    deployed, confirmation = confirmed_variant(evaluation)
    write_json(args.out, {"schema": SCHEMA, "chosen_recipe": recipes[chosen], "recipes": recipes,
                          "deployed_recipe": recipes[deployed], "deployed_variant": deployed,
                          "confirmation_mean_loss": confirmation,
                          "objective": "mean course loss for paired 12-day subsets on development months",
                          **evaluation})


def serve(args):
    selection = _read(args.selection)
    if selection.get("schema") != SCHEMA:
        raise ValueError("unsupported deployment plan")
    recipe = selection.get("deployed_recipe", selection["chosen_recipe"])
    train, target = prediction_inputs(args)
    if recipe["family"] == "supply":
        if args.coherent_context:
            raise ValueError("revised unit concentration requires its own supply context")
        if args.supply_context is None:
            raise ValueError("selected supply model requires --supply-context")
        full = _frame(args.train_features, args.train_context)
        train = attach_supply(full, args.supply_context).dropna(subset=["price"])
        if args.train_before:
            train = train[train["day"].lt(pd.Timestamp(args.train_before))]
        with tempfile.TemporaryDirectory(prefix="deployment-supply-") as scratch:
            issued = Path(scratch) / "test.parquet"
            write_supply(args.test_db, issued)
            target = attach_supply(target, issued)
    write_predictions(args, target, _predict(train, target, recipe, args.threads),
                      selection.get("deployed_variant", selection["chosen_by_development_loss"]))


def main():
    parser = argparse.ArgumentParser(prog="python -m net_load.deployment")
    subs = parser.add_subparsers(dest="action", required=True)
    choose = subs.add_parser("select")
    serve_model = subs.add_parser("predict")
    for action in (choose, serve_model):
        action.add_argument("train_features", type=Path)
        action.add_argument("train_context", type=Path)
        action.add_argument("--supply-context", type=Path)
        action.add_argument("--threads", type=int, default=4)
        action.add_argument("--out", type=Path, required=True)
    choose.add_argument("--reports", type=Path, required=True)
    serve_model.add_argument("test_db", type=Path)
    serve_model.add_argument("--selection", type=Path, required=True)
    serve_model.add_argument("--test-context", type=Path)
    serve_model.add_argument("--coherent-context", action="store_true")
    serve_model.add_argument("--train-before")
    serve_model.add_argument("--template", type=Path)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    (select if args.action == "select" else serve)(args)


if __name__ == "__main__":
    main()
