"""Predict full-day price curves by matching known net-load profiles."""
import json

import numpy as np
import pandas as pd

from market_price.blend import REGIONS
from rewrite_lab.certify import write_json

from .recency_study import BASE, _predict as boosted
from .study import _frame, _held, _metrics, paired_experiment_cli, prediction_inputs, write_predictions
from .window_risk import profile

BASELINE = "analog_boosted"
PARAMETERS = {"analog_k5": (5, 1.0), "analog_k15": (15, 1.0),
              "blend_k5": (5, 0.5), "blend_k15": (15, 0.5), "blend_k30": (30, 0.5)}
NAMES = (BASELINE, *PARAMETERS)
SIGNALS = ["net_exact", "demand", "firm_capacity", "system_net_exact"]
DEVELOPMENT = ("1997-03-01", "1997-05-01", "1997-07-01", "1997-09-01")
ASSESSMENT = ("1997-10-01", "1997-11-01", "1997-12-01")


def _blocks(frame, *, strict):
    ordered = frame.sort_values(["day", "slot"])
    for day, rows in ordered.groupby("day", sort=True):
        if len(rows) != 288 or rows["slot"].tolist() != list(range(288)):
            if strict:
                raise ValueError(f"analog prediction requires a full day at {day}")
            continue
        yield rows


def _signature(days):
    raw = np.stack([part[SIGNALS].to_numpy(dtype=float) for part in days])
    blocks = raw.reshape(len(days), 24, 12, len(SIGNALS))
    counts = np.isfinite(blocks).sum(axis=2)
    totals = np.where(np.isfinite(blocks), blocks, 0.).sum(axis=2)
    averages = np.divide(totals, counts, out=np.full_like(totals, np.nan), where=counts > 0)
    return averages.reshape(len(days), -1)


def analogue_predictions(train, target, neighbors):
    limited = train[train["day"].ge(train["day"].max()-pd.Timedelta(days=179))]
    results = {k: np.full(len(target), np.nan) for k in neighbors}
    indexed = target.reset_index(drop=True)
    for region in REGIONS:
        history = list(_blocks(limited[limited["region"].eq(region)], strict=False))
        request = list(_blocks(indexed[indexed["region"].eq(region)], strict=True))
        if not request:
            continue
        if len(history) < max(neighbors):
            raise ValueError(f"insufficient complete earlier days for {region}")
        h, q = _signature(history), _signature(request)
        count = np.isfinite(h).sum(axis=0)
        center = np.divide(np.where(np.isfinite(h), h, 0.).sum(axis=0), count,
                           out=np.zeros(h.shape[1]), where=count > 0)
        hist = np.where(np.isfinite(h), h, center)
        scale = hist.std(axis=0)
        active = scale > 1e-8
        price = np.stack([part["price"].to_numpy() for part in history])
        for row, shape in zip(request, q):
            sample = np.where(np.isfinite(shape), shape, center)
            distance = np.mean(((hist[:, active]-sample[active])/scale[active])**2, axis=1) if active.any() else np.zeros(len(hist))
            rank = np.argsort(distance, kind="stable")
            for k in neighbors:
                nearest = rank[:k]
                relative = distance[nearest]-distance[nearest[0]]
                weights = np.exp(-relative)
                results[k][row.index.to_numpy()] = np.average(price[nearest], weights=weights, axis=0)
    if any(not np.isfinite(values).all() for values in results.values()):
        raise ValueError("analog model did not cover every requested time/region key")
    return results


def forecasts(train, target, names, threads):
    output = {}
    blend_names = [name for name in names if name != BASELINE]
    needs_tree = BASELINE in names or any(PARAMETERS[name][1] < 1 for name in blend_names)
    if needs_tree:
        tree = boosted(train, target, BASE, threads)
        if BASELINE in names:
            output[BASELINE] = tree
    if blend_names:
        neighbors = {PARAMETERS[name][0] for name in blend_names}
        analog = analogue_predictions(train, target, neighbors)
        for name in blend_names:
            k, share = PARAMETERS[name]
            output[name] = analog[k] if share == 1 else share*analog[k] + (1-share)*tree
    return output


def _fold(frame, opening, names, threads):
    cutoff = pd.Timestamp(opening)
    train = frame[frame["day"].lt(cutoff)]
    complete = _held(frame, cutoff, sample_days=None)
    predictions = forecasts(train, complete, names, threads)
    subsets = profile(complete, predictions, BASELINE, seed=int(opening.replace("-", "")))
    sample = _held(frame, cutoff)
    keep = complete["day"].isin(sample["day"]).to_numpy()
    print(json.dumps({"date": opening, "mean_loss": {k:v["mean_loss"] for k,v in subsets.items()}}),
          flush=True)
    return {"subsets": subsets, "fixed_12_days": _metrics(sample, {k:p[keep] for k,p in predictions.items()})}


def study(args):
    frame = _frame(args.train_features, args.train_context).dropna(subset=["price"])
    dev = {date: _fold(frame, date, NAMES, args.threads) for date in DEVELOPMENT}
    average = {name: float(np.mean([fold["subsets"][name]["mean_loss"] for fold in dev.values()]))
               for name in NAMES}
    chosen = min(average, key=average.__getitem__)
    print(json.dumps({"chosen_before_assessment": chosen}), flush=True)
    assessment = {date: _fold(frame, date, tuple(dict.fromkeys([BASELINE, chosen])), args.threads)
                  for date in ASSESSMENT}
    write_json(args.out, {"chosen_by_development_loss": chosen, "mean_subset_dev_loss": average,
                          "development": dev, "assessment": assessment})


def predict(args):
    option = json.loads(args.selection.read_text(encoding="utf-8"))["chosen_by_development_loss"]
    if option not in NAMES:
        raise ValueError("unsupported analog policy")
    train, target = prediction_inputs(args)
    write_predictions(args, target, forecasts(train, target, (option,), args.threads)[option], option)


if __name__ == "__main__":
    paired_experiment_cli("net_load.analog_study", study, predict)
