"""Use historical offer bands as an auxiliary target without inference-time bids."""
import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from market_price.data import KEYS
from market_price.models import fit_tree
from rewrite_lab.certify import write_json

from .features import CONTEXT_FEATURES
from .metric_fit import historical_weights
from .study import _frame, prediction_inputs, write_predictions
from .tune import HOLDOUT_DATES, LEVELS, TUNE_DATES
from .window_risk import compare_paired_forecasts

THRESHOLDS = (-25, 0, 40, 80, 200, 1000)
OFFER_COLUMNS = [f"offer{i}" for i in range(len(THRESHOLDS))]
BASE = "weighted60"
AUXILIARY = {BASE: 0.0, "bid10_percent": .10, "bid25_percent": .25, "proxyless_clip": .25}


def write_offer_context(db, output):
    source = str(Path(db).resolve(strict=True))
    output.parent.mkdir(parents=True, exist_ok=True)
    aggregates = []
    for threshold, name in zip(THRESHOLDS, OFFER_COLUMNS):
        amounts = [
            f"CASE WHEN price_band_{i}<={threshold} AND isfinite(price_band_{i}) "
            f"AND isfinite(volume_band_{i}) AND volume_band_{i}>=0 THEN volume_band_{i} ELSE 0 END"
            for i in range(1, 11)
        ]
        aggregate = " + ".join(amounts)
        aggregates.append(f"sum(least(capacity, ({aggregate}))) AS {name}")
    fields = ", ".join(aggregates)
    with duckdb.connect(config={"threads": 2, "memory_limit": "1500MB"}) as conn:
        conn.execute(f"""
            CREATE TEMP TABLE historical_offers AS
            SELECT region, time, {fields} FROM sqlite_scan(?, 'Gen')
            WHERE type=0 AND isfinite(capacity) AND capacity>=0
            GROUP BY region,time
        """, [source])
        conn.execute("COPY historical_offers TO ? (FORMAT PARQUET, COMPRESSION ZSTD)", [str(output)])


def observed_proxy(need, supply):
    need = np.asarray(need, dtype=float)
    supply = np.asarray(supply, dtype=float)
    if supply.shape != (len(need), len(THRESHOLDS)):
        raise ValueError("expected one supply curve per residual demand")
    valid = np.isfinite(supply).all(axis=1) & np.isfinite(need)
    if (np.diff(supply[valid], axis=1) < -1e-8).any():
        raise ValueError("historical offer totals must be nondecreasing")
    crossed = supply >= need[:, None]
    position = crossed.argmax(axis=1)
    columns = np.arange(len(need))
    left = np.maximum(0, position-1)
    left_supply, right_supply = supply[columns, left], supply[columns, position]
    thresholds = np.asarray(THRESHOLDS, dtype=float)
    gap = right_supply-left_supply
    share = np.divide(need-left_supply, gap, out=np.zeros(len(need)), where=gap>0)
    output = thresholds[left]+np.clip(share,0,1)*(thresholds[position]-thresholds[left])
    return np.where(valid & crossed.any(axis=1), output, np.nan)


def _attach(training, offers):
    with duckdb.connect() as conn:
        cache = conn.execute("SELECT * FROM read_parquet(?)", [str(offers)]).fetchdf()
    train = training.merge(cache, on=KEYS, how="left", validate="one_to_one")
    train["offer_proxy"] = observed_proxy(train["net_exact"], train[OFFER_COLUMNS])
    return train.drop(columns=OFFER_COLUMNS)


def clipped_targets(fit, cutoff):
    actual = fit["price"]
    groups = actual.groupby(fit["region"])
    return actual.clip(groups.transform("quantile", q=cutoff),
                       groups.transform("quantile", q=1-cutoff))


def _targets(fit, name):
    actual = fit["price"]
    strength = AUXILIARY[name]
    if name == "proxyless_clip":
        comparator = clipped_targets(fit, .005)
    else:
        matched = actual - fit["offer_proxy"]
        bias = matched.groupby(fit["region"]).transform("median")
        comparator = (fit["offer_proxy"]+bias).fillna(actual)
    return actual*(1-strength) + comparator*strength


def predict_many(train, target, names, threads):
    boundary = train["day"].max()-pd.Timedelta(days=59)
    fitting = train[train["day"].ge(boundary)]
    weights = historical_weights(fitting)
    results = {}
    for name in names:
        inputs = fitting if name == BASE else fitting.assign(price=_targets(fitting, name))
        model = fit_tree(inputs, CONTEXT_FEATURES, threads=threads, options=LEVELS["smooth"],
                         course_row_weights=weights)
        results[name] = model.predict(target[CONTEXT_FEATURES])
    return results


def study(args):
    whole = _frame(args.train_features, args.train_context).dropna(subset=["price"])
    frame = _attach(whole, args.train_offers)
    results = compare_paired_forecasts(frame, predict_many, BASE, tuple(AUXILIARY),
                                       TUNE_DATES, HOLDOUT_DATES, args.threads)
    write_json(args.out, results)


def predict(args):
    name = json.loads(args.selection.read_text(encoding="utf-8"))["chosen_by_development_loss"]
    train, target = prediction_inputs(args)
    if name.startswith("bid"):
        train = _attach(train, args.train_offers)
    write_predictions(args, target, predict_many(train, target, (name,), args.threads)[name], name)


def main():
    parser = argparse.ArgumentParser(prog="python -m net_load.bid_auxiliary")
    subs = parser.add_subparsers(dest="action", required=True)
    extraction = subs.add_parser("context")
    extraction.add_argument("database", type=Path)
    extraction.add_argument("--out", type=Path, required=True)
    for mode in ("loss-study", "predict"):
        command = subs.add_parser(mode)
        command.add_argument("train_features", type=Path)
        command.add_argument("train_context", type=Path)
        command.add_argument("--train-offers", type=Path, required=True)
        command.add_argument("--threads", type=int, default=2)
        command.add_argument("--out", type=Path, required=True)
        if mode == "predict":
            command.add_argument("test_db", type=Path)
            command.add_argument("--selection", type=Path, required=True)
            command.add_argument("--test-context", type=Path)
            command.add_argument("--coherent-context", action="store_true")
            command.add_argument("--train-before")
            command.add_argument("--template", type=Path)
    args = parser.parse_args()
    if args.action == "context":
        write_offer_context(args.database, args.out)
    else:
        if args.threads < 1:
            parser.error("threads must be positive")
        (study if args.action == "loss-study" else predict)(args)


if __name__ == "__main__":
    main()
