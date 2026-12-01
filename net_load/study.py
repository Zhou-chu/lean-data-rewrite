"""Plan-locked comparison under the course normalized squared-error loss."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from market_price.blend import REGIONS
from market_price.data import FEATURES, KEYS, extract, read_features
from market_price.models import evaluate, fit_tree
from rewrite_lab.certify import write_json

from .features import CONTEXT_FEATURES, DAY_FEATURES, augment, read_context, write_context

BASE = "capacity_full"
FITS = {
    BASE: (FEATURES, None),
    "ramps_full": (CONTEXT_FEATURES, None),
    "ramps_120d": (CONTEXT_FEATURES, 120),
    "day_shape_full": (DAY_FEATURES, None),
    "day_shape_120d": (DAY_FEATURES, 120),
}
ENSEMBLES = {
    "ramps_full_recent": ("ramps_full", "ramps_120d"),
    "day_full_recent": ("day_shape_full", "day_shape_120d"),
    "capacity_ramps": (BASE, "ramps_full"),
}
CANDIDATES = (*FITS, *ENSEMBLES)
DEVELOPMENT = ("1997-09-01", "1997-10-01", "1997-11-01")
ASSESSMENT = "1997-12-01"


def _frame(features, context):
    base = read_features(features)
    joined = augment(base, read_context(context))
    return joined.sort_values(["time", "region"], ignore_index=True)


def _held(frame, date, *, sample_days=12, span_days=28):
    end = date + pd.Timedelta(days=span_days)
    window = frame[frame["day"].ge(date) & frame["day"].lt(end)]
    eligible = window.groupby(["day", "region"], sort=True)["slot"].nunique().unstack()
    eligible = eligible.reindex(columns=REGIONS).eq(288).all(axis=1)
    complete = eligible[eligible].index
    if sample_days is not None and len(complete) < sample_days:
        raise ValueError(f"need {sample_days} complete observed days at {date.date()}")
    sample = (complete if sample_days is None else
              complete[np.random.default_rng(42).choice(len(complete), sample_days, replace=False)])
    return window[window["day"].isin(sample)].reset_index(drop=True)


def _fit_predictions(train, target, names):
    members = sorted({base for name in names for base in ENSEMBLES.get(name, (name,))})
    scores = {}
    for name in members:
        features, days = FITS[name]
        fit = train
        if days is not None:
            threshold = train["day"].max() - pd.Timedelta(days=days-1)
            fit = train[train["day"].ge(threshold)]
        scores[name] = fit_tree(fit, features).predict(target[features])
    return {name: np.mean([scores[base] for base in ENSEMBLES[name]], axis=0)
            if name in ENSEMBLES else scores[name] for name in names}


def _metrics(target, predictions):
    outputs = {}
    for name, pred in predictions.items():
        result = evaluate(target["region"], target["price"], pred)
        result["loss"] = (1 / result["score"] - 1)**2
        outputs[name] = result
    return outputs


def _fold(frame, date, candidates):
    cutoff = pd.Timestamp(date)
    fit = frame[frame["day"].lt(cutoff)]
    target = _held(frame, cutoff)
    return {
        "train_rows": len(fit), "test_rows": len(target),
        "days": sorted(target["day"].dt.strftime("%Y-%m-%d").unique()),
        "candidates": _metrics(target, _fit_predictions(fit, target, candidates)),
    }


def loss_study(args):
    frame = _frame(args.train_features, args.train_context).dropna(subset=["price"])
    dev = {}
    for date in DEVELOPMENT:
        dev[date] = _fold(frame, date, CANDIDATES)
        print(json.dumps({"development_fold": date, "loss": {
            name: outcome["loss"] for name, outcome in dev[date]["candidates"].items()
        }}), flush=True)
    averages = {name: float(np.mean([fold["candidates"][name]["loss"] for fold in dev.values()]))
                for name in CANDIDATES}
    champion = min(CANDIDATES, key=averages.__getitem__)
    assessment = _fold(frame, ASSESSMENT, tuple(dict.fromkeys([BASE, champion])))
    report = {"chosen_by_development_loss": champion, "selection_loss": averages,
              "objective": "mean development-fold regional weighted normalized squared error",
              "development": dev, "assessment_start": ASSESSMENT, "assessment": assessment}
    write_json(args.out, report)
    print(json.dumps({"selection": champion, "assessment_loss":
                      {name: m["loss"] for name, m in assessment["candidates"].items()}}), flush=True)


def prediction_inputs(args, *, feature_transform=None):
    train = _frame(args.train_features, args.train_context)
    if feature_transform is not None:
        train = feature_transform(train)
    train = train.dropna(subset=["price"])
    if args.train_before:
        train = train[train["day"].lt(pd.Timestamp(args.train_before))]
    frames = extract(args.test_db)
    if train.empty or frames["day"].min() <= train["day"].max():
        raise ValueError("training ends before the earliest test day, set --train-before if needed")
    counts = frames.groupby(["day", "region"])["slot"].nunique().unstack().reindex(columns=REGIONS)
    if len(counts) != 12 or not counts.eq(288).all().all():
        raise ValueError("test input must contain all 288 intervals for each region on 12 days")
    if args.test_context:
        coherent = args.coherent_context
        output = augment(frames, read_context(args.test_context, authoritative=coherent),
                         authoritative=coherent)
    else:
        if args.coherent_context:
            raise ValueError("--coherent-context requires --test-context with current issued values")
        with tempfile.TemporaryDirectory(prefix="net-context-") as root:
            context_path = Path(root) / "test.parquet"
            write_context(args.test_db, context_path)
            output = augment(frames, read_context(context_path))
    return train, feature_transform(output) if feature_transform is not None else output


def write_predictions(args, output, prices, selection):
    keys = output[KEYS].copy()
    keys["price"] = prices
    if not np.isfinite(keys["price"]).all():
        raise ValueError("non-finite predictions")
    if args.template:
        template = pd.read_csv(args.template, usecols=KEYS)
        ordered = template.merge(keys, on=KEYS, how="left", validate="one_to_one")
        if len(ordered) != len(keys) or ordered["price"].isna().any():
            raise ValueError("template does not match inference keys")
        keys = ordered
    args.out.parent.mkdir(parents=True, exist_ok=True)
    keys[[*KEYS, "price"]].to_csv(args.out, index=False, float_format="%.8f")
    print(json.dumps({"selected": selection, "rows": len(keys)}))


def predict(args):
    selection = json.loads(args.selection.read_text(encoding="utf-8"))["chosen_by_development_loss"]
    if selection not in CANDIDATES:
        raise ValueError("unsupported model selection")
    train, output = prediction_inputs(args)
    write_predictions(args, output, _fit_predictions(train, output, (selection,))[selection], selection)


def paired_experiment_cli(module, study, forecast):
    """Shared inputs for the controlled paired-loss studies."""
    parser = argparse.ArgumentParser(prog=f"python -m {module}")
    sub = parser.add_subparsers(dest="action", required=True)
    for mode in ("loss-study", "predict"):
        action = sub.add_parser(mode)
        action.add_argument("train_features", type=Path)
        action.add_argument("train_context", type=Path)
        action.add_argument("--threads", type=int, default=2)
        action.add_argument("--out", type=Path, required=True)
    prediction = sub.choices["predict"]
    prediction.add_argument("test_db", type=Path)
    prediction.add_argument("--selection", type=Path, required=True)
    prediction.add_argument("--train-before")
    prediction.add_argument("--template", type=Path)
    prediction.add_argument("--test-context", type=Path)
    prediction.add_argument("--coherent-context", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    (study if args.action == "loss-study" else forecast)(args)
