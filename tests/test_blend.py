import random
import unittest
from fractions import Fraction

from market_price.blend import (
    REGIONS, WEIGHTS, best_grid_weight, collect, direct_grid_risk, risk_at,
)


class BlendTests(unittest.TestCase):
    def test_partition_and_grid_agree_with_row_scan(self):
        rng = random.Random(43)
        rows = [
            (r, rng.randrange(-40, 41), rng.randrange(-40, 41), rng.randrange(-40, 41))
            for r in REGIONS for _ in range(21)
        ]
        a, b = collect(rows[:45]), collect(rows[45:])
        combined = {r: a[r] + b[r] for r in REGIONS}
        self.assertEqual(collect(rows), combined)
        for grids in (1, 2, 11, 100):
            for k in range(grids + 1):
                self.assertEqual(risk_at(combined, k, grids), direct_grid_risk(rows, k, grids))
            self.assertEqual(
                best_grid_weight(combined, grids),
                min(range(grids + 1), key=lambda k: direct_grid_risk(rows, k, grids)),
            )

    def test_boundary_flat_and_tie(self):
        for target, low, high, expected in [(100, 0, 10, 9), (1, 2, 3, 0), (4, 2, 2, 0)]:
            rows = [(r, target, low, high) for r in REGIONS]
            self.assertEqual(best_grid_weight(collect(rows), 9), expected)
        rows = [(r, 3, 2, 4) for r in REGIONS]
        self.assertEqual(best_grid_weight(collect(rows), 3), 1)

    def test_score_has_fixed_region_weights_and_rejects_zero_energy(self):
        rows = [(r, 1, 0 if r == "R1" else 1, 1) for r in REGIONS]
        self.assertEqual(risk_at(collect(rows), 0, 10), Fraction(36, 100))
        self.assertEqual(sum(WEIGHTS.values()), 1)
        with self.assertRaisesRegex(ValueError, "zero price energy"):
            risk_at(collect([("R1", 0, 0, 0)]), 0, 1)
