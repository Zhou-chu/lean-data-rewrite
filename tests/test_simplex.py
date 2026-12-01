from fractions import Fraction
import random
import unittest

import pandas as pd

from market_price.blend import REGIONS, WEIGHTS
from net_load.crossfit import eligible_origins
from net_load.simplex import choose, choose_summaries, collect, risk


class SimplexTests(unittest.TestCase):
    def test_covariance_moments_equal_direct_aggregation_on_entire_lattice(self):
        rng = random.Random(14)
        rows = [(r, *(rng.randrange(-10, 11) for _ in range(4)))
                for r in REGIONS for _ in range(9)]
        grid = 7
        summary = collect(rows)
        direct_risks = {}
        for a in range(grid+1):
            for b in range(grid+1-a):
                norm = {r: [0, 0] for r in REGIONS}
                for r, y, base, one, two in rows:
                    error = grid*(y-base)-a*(one-base)-b*(two-base)
                    norm[r][0] += error**2
                    norm[r][1] += y**2
                direct = sum(WEIGHTS[r]*Fraction(v[0], grid**2*v[1]) for r,v in norm.items())
                self.assertEqual(risk(summary, dict.fromkeys(REGIONS, (a,b)), grid), direct)
                direct_risks[a,b] = direct
        common = choose(rows, grid=grid)
        regional = choose(rows, grid=grid, shrink=Fraction(0))
        self.assertEqual(risk(summary, common, grid), min(direct_risks.values()))
        self.assertLessEqual(risk(summary, regional, grid), min(direct_risks.values()))

    def test_pooled_selection_retains_each_folds_normalizer(self):
        one = collect([(r, 1, 0, 2, 4) for r in REGIONS])
        two = collect([(r, 40, 0, 20, 50) for r in REGIONS])
        grid = 8
        choices = choose_summaries([one, two], grid)
        actual = risk(one, choices, grid) + risk(two, choices, grid)
        candidates = [dict.fromkeys(REGIONS, (a,b))
                      for a in range(grid+1) for b in range(grid+1-a)]
        self.assertEqual(actual, min(risk(one, x, grid)+risk(two, x, grid) for x in candidates))

    def test_eligible_origins_are_earlier_complete_month_windows(self):
        cutoff = pd.Timestamp("1997-03-01")
        days = eligible_origins(cutoff)
        self.assertEqual(days[0], pd.Timestamp("1996-12-01"))
        self.assertTrue(all(day+pd.Timedelta(days=28) <= cutoff for day in days))
