"""Switch only the calibration computation; both routes share a decision contract."""
from dataclasses import dataclass

from rewrite_lab.certify import check_receipt

from .blend import WEIGHTS, best_grid_weight, collect, scan_grid
from .rule import QuadraticFamily


@dataclass(frozen=True)
class Decision:
    k: int
    grid: int
    route: str
    reason: str | None


def choose(rows, grid, receipt_path=None):
    # The guards justify the adapter domain. Positive region energy is checked
    # independently by both scoring routes, because it also defines the metric.
    if type(grid) is not int or grid < 1:
        raise ValueError("grid must be a positive integer")
    if any(region not in WEIGHTS or type(y) is not int or type(low) is not int or type(high) is not int
           for region, y, low, high in rows):
        raise ValueError("expected finite lattice rows for the five known regions")
    if receipt_path is None:
        reason = "no local proof receipt requested"
    else:
        try:
            check_receipt(receipt_path, QuadraticFamily())
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            reason = str(exc)
        else:
            return Decision(best_grid_weight(collect(rows), grid), grid, "moments", None)
    return Decision(scan_grid(rows, grid), grid, "row_scan", reason)
