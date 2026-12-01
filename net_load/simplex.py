"""Exact grid search over the mixture of three predictors."""
from fractions import Fraction

from market_price.blend import REGIONS, WEIGHTS


def collect(rows):
    sums = {r: [0]*7 for r in REGIONS}
    for region, actual, base, first, second in rows:
        r, d, e = actual-base, first-base, second-base
        terms = (actual*actual, r*r, r*d, r*e, d*d, d*e, e*e)
        current = sums[region]
        for i, value in enumerate(terms):
            current[i] += value
    if any(s[0] <= 0 for s in sums.values()):
        raise ValueError("positive regional price energy is required")
    return sums


def _numerator(s, a, b, grid):
    _, rr, r1, r2, d11, d12, d22 = s
    return grid*grid*rr - 2*grid*(a*r1+b*r2) + a*a*d11 + 2*a*b*d12 + b*b*d22


def risk(summary, weights, grid):
    return sum(WEIGHTS[r]*Fraction(_numerator(summary[r], *weights[r], grid),
                                   grid*grid*summary[r][0])
               for r in REGIONS)


def choose(rows, grid=20, *, shrink=None):
    """Return a common optimum and optional region-specific penalized optima."""
    return choose_summaries([collect(rows)], grid, shrink=shrink)


def choose_summaries(summaries, grid=20, *, shrink=None):
    """Each slice retains its own price energy before its risks are averaged."""
    if type(grid) is not int or grid < 1 or (shrink is not None and shrink < 0):
        raise ValueError("expected positive grid and nonnegative shrinkage")
    if not summaries:
        raise ValueError("expected at least one calibration fold")
    lattice = [(a,b) for a in range(grid+1) for b in range(grid+1-a)]
    weighted = {
        r: tuple((fold[r], WEIGHTS[r]/fold[r][0]) for fold in summaries) for r in REGIONS
    }

    def regional_objective(region, pair):
        return sum(weight * _numerator(stats, *pair, grid) for stats, weight in weighted[region])

    anchor = min(lattice, key=lambda pair: sum(regional_objective(r, pair) for r in REGIONS))
    if shrink is None:
        return dict.fromkeys(REGIONS, anchor)
    out = {}
    for r in REGIONS:
        # Curvature-relative regularization in each region's own squared-error units.
        strength = shrink * sum(weight * Fraction(stats[4]+stats[6], 2)
                                for stats, weight in weighted[r])
        k, l = anchor
        out[r] = min(lattice, key=lambda pair: regional_objective(r, pair)
                     + strength*((pair[0]-k)**2+(pair[1]-l)**2))
    return out
