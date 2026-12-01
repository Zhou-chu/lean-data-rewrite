"""Chronological fitting and direct floating-point reporting."""
import math

import lightgbm as lgb
import numpy as np
import pandas as pd

from .blend import REGIONS, WEIGHTS
from .data import FEATURES, LOAD

SCALE = 1_000_000


class CalendarMean:
    def fit(self, frame):
        self.by_slot = frame.groupby(["region", "slot"])["price"].mean()
        self.by_region = frame.groupby("region")["price"].mean()
        self.overall = frame["price"].mean()
        return self

    def predict(self, frame):
        keys = pd.MultiIndex.from_frame(frame[["region", "slot"]])
        known = self.by_slot.reindex(keys).to_numpy()
        regional = frame["region"].map(self.by_region).fillna(self.overall).to_numpy()
        return np.where(np.isfinite(known), known, regional)


def squared_loss_weights(frame, observation_weights=None):
    """Row weights are proportional to the course weight divided by regional label energy."""
    if observation_weights is None:
        by_region = frame.groupby("region")["price"].apply(lambda y: np.dot(y, y))
    else:
        multipliers = np.asarray(observation_weights, dtype=float)
        if multipliers.shape != (len(frame),) or not np.isfinite(multipliers).all() or (multipliers <= 0).any():
            raise ValueError("observation weights must be positive and aligned to rows")
        by_region = (frame["price"]**2 * multipliers).groupby(frame["region"]).sum()
    weights = frame["region"].map({r: float(WEIGHTS[r]) / e for r, e in by_region.items() if e > 0})
    if observation_weights is not None:
        weights = weights * multipliers
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("training requires positive price energy for observed regions")
    return weights / weights.mean()


def fit_tree(frame, features=FEATURES, *, threads=4, options=None, observation_weights=None,
             course_row_weights=None):
    if course_row_weights is None:
        weights = squared_loss_weights(frame, observation_weights)
    else:
        if observation_weights is not None:
            raise ValueError("supply only one type of training weight")
        weights = np.asarray(course_row_weights, dtype=float)
        if weights.shape != (len(frame),) or not np.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("course row weights must be positive and aligned to training rows")
        weights = weights / weights.mean()
    defaults = dict(
        n_estimators=240, learning_rate=0.05, num_leaves=31, min_child_samples=50,
        random_state=42, deterministic=True, force_col_wise=True, n_jobs=threads,
        verbosity=-1,
    )
    model = lgb.LGBMRegressor(**(defaults | (options or {})))
    return model.fit(frame[features], frame["price"], sample_weight=weights,
                     categorical_feature=["region_id"])


def lattice_rows(region, target, low, high):
    # Convert before products so Python uses arbitrary-precision integers.
    arrays = [tuple(round(float(x) * SCALE) for x in values) for values in (target, low, high)]
    return list(zip(region, *arrays))


def evaluate(region, actual, pred):
    region = np.asarray(region)
    actual, pred = np.asarray(actual, dtype=float), np.asarray(pred, dtype=float)
    if not np.isfinite(actual).all() or not np.isfinite(pred).all():
        raise ValueError("score requires finite labels and predictions")
    risk = 0.0
    per_region = {}
    for r in REGIONS:
        mask = region == r
        y, e = actual[mask], actual[mask] - pred[mask]
        energy = float(np.dot(y, y))
        if energy <= 0 or not math.isfinite(energy):
            raise ValueError(f"{r} needs positive finite price energy")
        nrmse = float(np.linalg.norm(e) / math.sqrt(energy))
        risk += float(WEIGHTS[r]) * nrmse**2
        per_region[r] = {"rows": len(y), "nrmse": nrmse, "mae": float(np.abs(e).mean())}
    negative = actual < 0
    extreme = np.abs(actual) >= np.quantile(np.abs(actual), .99)
    return {
        "score": 1 / (1 + math.sqrt(risk)),
        "mae": float(np.abs(actual - pred).mean()),
        "negative_rows": int(negative.sum()),
        "negative_mae": float(np.abs(actual[negative] - pred[negative]).mean()) if negative.any() else None,
        "top_abs_percentile_mae": float(np.abs(actual[extreme] - pred[extreme]).mean()),
        "regions": per_region,
    }


def predictions(tree, calendar, frame, features=FEATURES):
    return calendar.predict(frame), tree.predict(frame[features])
