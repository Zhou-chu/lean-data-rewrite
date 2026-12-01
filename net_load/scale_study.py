"""Check whether unitless regional targets let a shared tree pool zones better."""
import json

import numpy as np
import pandas as pd

from market_price.models import fit_tree
from rewrite_lab.certify import write_json

from .features import DAY_FEATURES
from .study import _frame, paired_experiment_cli, prediction_inputs, write_predictions
from .window_risk import compare_validation_windows

BASELINE = "price_units"
ESTIMATORS = {BASELINE: None, "scale28": 28, "scale56": 56, "scale120": 120}
DEVELOPMENT = ("1997-03-01", "1997-05-01", "1997-07-01", "1997-09-01")
ASSESSMENT = ("1997-10-01", "1997-11-01", "1997-12-01")


def _predict(train, target, name, threads):
    fitted = train[train["day"].ge(train["day"].max()-pd.Timedelta(days=119))]
    window = ESTIMATORS[name]
    if window is None:
        return fit_tree(fitted, DAY_FEATURES, threads=threads).predict(target[DAY_FEATURES])
    use = fitted["day"].ge(fitted["day"].max()-pd.Timedelta(days=window-1))
    scales = np.sqrt(fitted.loc[use].groupby("region")["price"].apply(lambda y: np.mean(y*y)))
    train_scale = fitted["region"].map(scales)
    target_scale = target["region"].map(scales)
    if not ((train_scale > 0).all() and (target_scale > 0).all()):
        raise ValueError("normalization requires positive training price RMS for every served region")
    unitless = fitted.assign(price=fitted["price"]/train_scale)
    model = fit_tree(unitless, DAY_FEATURES, threads=threads)
    return model.predict(target[DAY_FEATURES])*target_scale.to_numpy()


def study(args):
    frame = _frame(args.train_features, args.train_context).dropna(subset=["price"])
    outcomes = compare_validation_windows(frame, _predict, BASELINE, tuple(ESTIMATORS),
                                          DEVELOPMENT, ASSESSMENT, args.threads)
    write_json(args.out, outcomes)


def forecast(args):
    option = json.loads(args.selection.read_text(encoding="utf-8"))["chosen_by_development_loss"]
    if option not in ESTIMATORS:
        raise ValueError("unsupported regional scaling policy")
    train, test = prediction_inputs(args)
    write_predictions(args, test, _predict(train, test, option, args.threads), option)


if __name__ == "__main__":
    paired_experiment_cli("net_load.scale_study", study, forecast)
