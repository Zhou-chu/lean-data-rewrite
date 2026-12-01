"""Compare engine diversity under the same loss and proof-backed input features."""
import json

import numpy as np
import pandas as pd

from market_price.models import fit_tree, squared_loss_weights
from rewrite_lab.certify import write_json

from .features import DAY_FEATURES
from .study import _frame, _held, _metrics, paired_experiment_cli, prediction_inputs, write_predictions
from .window_risk import profile

BASELINE = "net_shape_lightgbm"
CAT = "net_shape_catboost"
MIX = "net_shape_equal_mix"
CANDIDATES = (BASELINE, CAT, MIX)
DEVELOPMENT = ("1997-03-01", "1997-05-01", "1997-07-01", "1997-09-01")
ASSESSMENT = ("1997-10-01", "1997-11-01", "1997-12-01")


def _fit_cat(fit, test, threads, *, features=DAY_FEATURES, sample_weight=None):
    from catboost import CatBoostRegressor

    columns = [col for col in features if col != "region_id"] + ["region"]
    values = fit[columns]
    model = CatBoostRegressor(
        loss_function="RMSE", depth=7, iterations=440, learning_rate=0.045,
        l2_leaf_reg=5.0, thread_count=threads, verbose=False, random_seed=42,
        has_time=True, allow_writing_files=False, cat_features=["region"],
        one_hot_max_size=5, used_ram_limit="3gb",
    )
    weights = squared_loss_weights(fit) if sample_weight is None else sample_weight
    model.fit(values, fit["price"], sample_weight=weights)
    return model.predict(test[columns])


def _forecasts(fit, test, names, threads):
    recent = fit[fit["day"].ge(fit["day"].max()-pd.Timedelta(days=119))]
    output = {}
    if BASELINE in names or MIX in names:
        output[BASELINE] = fit_tree(recent, DAY_FEATURES, threads=threads).predict(test[DAY_FEATURES])
    if CAT in names or MIX in names:
        output[CAT] = _fit_cat(recent, test, threads)
    if MIX in names:
        output[MIX] = (output[BASELINE] + output[CAT])/2
    return {name: output[name] for name in names}


def _evaluation(frame, dates, names, threads):
    result = {}
    for date in dates:
        cutoff = pd.Timestamp(date)
        fit = frame[frame["day"].lt(cutoff)]
        complete = _held(frame, cutoff, sample_days=None)
        expected = _forecasts(fit, complete, names, threads)
        subset = profile(complete, expected, BASELINE, seed=int(date.replace("-", "")))
        official = _held(frame, cutoff)
        keep = complete["day"].isin(official["day"]).to_numpy()
        primary = _metrics(official, {key: value[keep] for key, value in expected.items()})
        result[date] = {"subset_profile": subset, "fixed_12_day_metrics": primary}
        print(json.dumps({"date": date, "expected_loss":
                          {k: v["mean_loss"] for k, v in subset.items()}}), flush=True)
    return result


def study(args):
    frame = _frame(args.train_features, args.train_context).dropna(subset=["price"])
    dev = _evaluation(frame, DEVELOPMENT, CANDIDATES, args.threads)
    averages = {key: float(np.mean([v["subset_profile"][key]["mean_loss"] for v in dev.values()]))
                for key in CANDIDATES}
    winner = min(averages, key=averages.__getitem__)
    print(json.dumps({"chosen_before_assessment": winner}), flush=True)
    test = _evaluation(frame, ASSESSMENT, tuple(dict.fromkeys([BASELINE, winner])), args.threads)
    write_json(args.out, {"chosen_by_development_loss": winner, "mean_subset_dev_loss": averages,
                          "development": dev, "assessment": test})


def forecast(args):
    choice = json.loads(args.selection.read_text(encoding="utf-8"))["chosen_by_development_loss"]
    if choice not in CANDIDATES:
        raise ValueError("unsupported boosting policy")
    train, test = prediction_inputs(args)
    write_predictions(args, test, _forecasts(train, test, (choice,), args.threads)[choice], choice)


if __name__ == "__main__":
    paired_experiment_cli("net_load.boosting_study", study, forecast)
