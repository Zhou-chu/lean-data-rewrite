"""Reusable day/region moments for the exact historical subset objective."""
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd

from market_price.blend import REGIONS, WEIGHTS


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


def sampled_weights(energy, sample_days=12, *, draws=8192, seed=92):
    """Estimate the same coefficients on a fixed uniform draw of date subsets."""
    energy = _checked_energy(energy, sample_days, 1)
    if draws < 1:
        raise ValueError("draw count must be positive")
    rng = np.random.default_rng(seed)
    members = np.asarray([rng.choice(len(energy), sample_days, replace=False) for _ in range(draws)])
    inverse = 1.0/energy[members].sum(axis=1)
    all_days = members.ravel()
    return np.column_stack([
        np.bincount(all_days, weights=np.repeat(inverse[:, index], sample_days), minlength=len(energy))
        * (float(WEIGHTS[region])/draws) for index, region in enumerate(REGIONS)
    ])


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


def daily_matrix(target, values):
    x = pd.DataFrame({"day":target["day"].to_numpy(),"region":target["region"].to_numpy(),
                      "value":values})
    return x.groupby(["day","region"],sort=True)["value"].sum().unstack().reindex(columns=REGIONS).to_numpy()
