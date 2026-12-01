"""Controlled loss ablation for Lean-guarded unit-capacity concentration features."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from market_price.models import fit_tree
from rewrite_lab.certify import write_json

from .features import DAY_FEATURES
from .study import _frame, _held, _metrics, prediction_inputs, write_predictions
from .supply import SUPPLY, attach_supply, write_supply

CONTROL = "net_shape_120d"
CANDIDATE = "net_shape_supply_120d"
DEVELOPMENT = ("1997-03-01", "1997-05-01", "1997-07-01", "1997-09-01")
ASSESSMENT = ("1997-10-01", "1997-11-01", "1997-12-01")


def _model(train, test, name, threads):
    fit = train[train["day"].ge(train["day"].max() - pd.Timedelta(days=119))]
    columns = DAY_FEATURES + (SUPPLY if name == CANDIDATE else [])
    return fit_tree(fit, columns, threads=threads).predict(test[columns])


def _assess(frame, dates, names, threads):
    result = {}
    for date in dates:
        cutoff = pd.Timestamp(date)
        train, test = frame[frame["day"].lt(cutoff)], _held(frame, cutoff)
        preds = {name: _model(train, test, name, threads) for name in names}
        result[date] = _metrics(test, preds)
        print(json.dumps({"date": date, "loss": {name: m["loss"] for name, m in result[date].items()}}),
              flush=True)
    return result


def loss_study(args):
    base = _frame(args.train_features, args.train_context)
    frame = attach_supply(base, args.supply_context).dropna(subset=["price"])
    development = _assess(frame, DEVELOPMENT, (CONTROL, CANDIDATE), args.threads)
    average = {name: float(np.mean([fold[name]["loss"] for fold in development.values()]))
               for name in (CONTROL, CANDIDATE)}
    selected = min(average, key=average.__getitem__)
    print(json.dumps({"selected_before_assessment": selected}), flush=True)
    assessment = _assess(frame, ASSESSMENT, tuple(dict.fromkeys([CONTROL, selected])), args.threads)
    write_json(args.out, {"chosen_by_development_loss": selected, "selection_loss": average,
                          "development": development, "assessment": assessment})


def forecast(args):
    selection = json.loads(args.selection.read_text(encoding="utf-8"))["chosen_by_development_loss"]
    if selection not in (CONTROL, CANDIDATE):
        raise ValueError("selection is not a known supply-shape model")
    train, target = prediction_inputs(args)
    if selection == CANDIDATE:
        if args.coherent_context:
            raise ValueError("revised unit concentration requires its own supply context")
        # The labeled training frame may have been cut to precede an historical demo.
        # Join before the cut so both key sets can be checked exactly.
        base = _frame(args.train_features, args.train_context)
        train = attach_supply(base, args.supply_context).dropna(subset=["price"])
        if args.train_before:
            train = train[train["day"].lt(pd.Timestamp(args.train_before))]
        with tempfile.TemporaryDirectory(prefix="supply-context-") as temporary:
            context = Path(temporary) / "test.parquet"
            write_supply(args.test_db, context)
            target = attach_supply(target, context)
    write_predictions(args, target, _model(train, target, selection, args.threads), selection)


def main():
    parser = argparse.ArgumentParser(prog="python -m net_load.supply_study")
    sub = parser.add_subparsers(dest="action", required=True)
    context = sub.add_parser("context")
    context.add_argument("db", type=Path)
    context.add_argument("--out", type=Path, required=True)
    for key in ("loss-study", "predict"):
        command = sub.add_parser(key)
        command.add_argument("train_features", type=Path)
        command.add_argument("train_context", type=Path)
        command.add_argument("supply_context", type=Path)
        command.add_argument("--threads", type=int, default=4)
        command.add_argument("--out", type=Path, required=True)
    predict = sub.choices["predict"]
    predict.add_argument("test_db", type=Path)
    predict.add_argument("--selection", type=Path, required=True)
    predict.add_argument("--train-before")
    predict.add_argument("--template", type=Path)
    predict.add_argument("--test-context", type=Path)
    predict.add_argument("--coherent-context", action="store_true")
    args = parser.parse_args()
    if args.action == "context":
        write_supply(args.db, args.out)
    elif args.action == "loss-study":
        loss_study(args)
    else:
        forecast(args)


if __name__ == "__main__":
    main()
