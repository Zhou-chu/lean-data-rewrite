"""Exact grid calibration under fixed regional weights and price energies."""
from fractions import Fraction

from market_price.blend import REGIONS, WEIGHTS, best_grid_weight, collect


def _nearest(vertex, grid):
    scaled = min(max(vertex, 0), 1) * grid
    low = scaled.numerator // scaled.denominator
    choices = (low, min(low + 1, grid))
    return min(choices, key=lambda k: abs(k - scaled))


def regional_weights(rows, grid=100, shrink=Fraction(0)):
    """Minimize each regional quadratic on a shared grid, with optional anchor shrinkage.

    A nondifferentiated region uses the global anchor when penalized and the
    smallest candidate when unpenalized. Both choices preserve its flat loss.
    """
    if type(grid) is not int or grid < 1 or shrink < 0:
        raise ValueError("grid must be positive and shrinkage nonnegative")
    summary = collect(rows)
    anchor = best_grid_weight(summary, grid)
    optimal = {}
    for region, stats in summary.items():
        if stats.dd == 0:
            optimal[region] = anchor if shrink else 0
            continue
        vertex = Fraction(stats.rd, stats.dd)
        if shrink:
            vertex = (vertex + shrink * Fraction(anchor, grid)) / (1 + shrink)
        optimal[region] = _nearest(vertex, grid)
    return anchor, optimal


def risk_for_weights(rows, choices, grid):
    numerators = dict.fromkeys(REGIONS, 0)
    energies = numerators.copy()
    for region, actual, low, high in rows:
        error = grid * (actual - low) - choices[region] * (high - low)
        numerators[region] += error**2
        energies[region] += actual**2
    if min(energies.values()) <= 0:
        raise ValueError("loss requires positive regional energies")
    return sum(WEIGHTS[r] * Fraction(numerators[r], grid**2 * energies[r]) for r in REGIONS)
