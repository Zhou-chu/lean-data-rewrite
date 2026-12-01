from fractions import Fraction
import random
import unittest

from market_price.blend import REGIONS
from net_load.regional import regional_weights, risk_for_weights


class RegionalLossTests(unittest.TestCase):
    def test_optimal_regional_choices_dominate_every_common_weight(self):
        rng = random.Random(28)
        grid = 12
        rows = [(r, rng.randint(-20, 20), rng.randint(-20, 20), rng.randint(-20, 20))
                for r in REGIONS for _ in range(19)]
        anchor, choices = regional_weights(rows, grid)
        regional = risk_for_weights(rows, choices, grid)
        self.assertLessEqual(regional, min(
            risk_for_weights(rows, dict.fromkeys(REGIONS, k), grid) for k in range(grid+1)
        ))
        self.assertEqual(
            regional_weights(rows, grid, shrink=Fraction(10**6))[1], dict.fromkeys(REGIONS, anchor)
        )

    def test_independent_weights_can_reach_perfect_calibration(self):
        rows = [(r, i+1, 0, 5) for i, r in enumerate(REGIONS)]
        _, choices = regional_weights(rows, grid=5)
        self.assertEqual(choices, {r: i+1 for i, r in enumerate(REGIONS)})
        self.assertEqual(risk_for_weights(rows, choices, 5), 0)
