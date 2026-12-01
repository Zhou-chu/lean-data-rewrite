"""Compare calibration algorithms on the same cached predictions."""
from statistics import median
from time import perf_counter

import numpy as np

from .blend import REGIONS, WEIGHTS, best_grid_weight, collect, scan_grid
from .dispatch import choose


def _numpy_parts(rows):
    grouped = {r: [] for r in REGIONS}
    for region, y, low, high in rows:
        grouped[region].append((y, y - low, high - low))
    parts = []
    for region, values in grouped.items():
        y, residual, move = np.asarray(values, dtype="float64").T
        parts.append((residual, move, float(WEIGHTS[region]) / np.dot(y, y)))
    return parts


def _numpy_scan(rows, grid):
    parts = _numpy_parts(rows)

    def risk(k):
        loss = 0.0
        for residual, move, factor in parts:
            error = residual - (k / grid) * move
            loss += factor * np.dot(error, error)
        return loss

    return min(range(grid + 1), key=risk)


def _numpy_vertex(rows, grid):
    parts = _numpy_parts(rows)
    a = sum(factor * np.dot(move, move) for _, move, factor in parts)
    b = sum(factor * np.dot(residual, move) for residual, move, factor in parts)
    center = min(max(b / a, 0), 1) * grid if a > 0 else 0
    left = int(center)
    right = min(left + 1, grid)
    return min((left, right), key=lambda k: abs(k - center))


def compare(rows, grid, *, repeats=3, receipt_path=None):
    functions = {
        "integer_row_scan": lambda: scan_grid(rows, grid),
        "numpy_row_scan_float64": lambda: _numpy_scan(rows, grid),
        "numpy_summary_vertex_float64": lambda: _numpy_vertex(rows, grid),
        "integer_summary_vertex": lambda: best_grid_weight(collect(rows), grid),
    }
    if receipt_path is not None:
        def guarded_dispatch():
            decision = choose(rows, grid, receipt_path)
            if decision.route != "moments":
                raise ValueError(f"benchmark receipt was not accepted: {decision.reason}")
            return decision.k

        functions["receipt_guarded_dispatch"] = guarded_dispatch
    timings = {name: [] for name in functions}
    winners = {}
    for rep in range(repeats):
        names = list(functions)
        for name in names[rep % len(names):] + names[:rep % len(names)]:
            start = perf_counter()
            winners[name] = functions[name]()
            timings[name].append(perf_counter() - start)
    exact_winners = {value for name, value in winners.items() if not name.startswith("numpy_")}
    if len(exact_winners) != 1:
        raise RuntimeError("calibration benchmark failed exact equality check")
    return {
        "rows": len(rows), "grid_candidates": grid + 1, "repeats": repeats, "winners": winners,
        "median_seconds": {name: median(seconds) for name, seconds in timings.items()},
        "scope": "cached predictions in memory, including grouping/summary, excluding model fitting",
    }
