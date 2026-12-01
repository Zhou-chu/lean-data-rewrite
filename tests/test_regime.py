from fractions import Fraction
import unittest

import numpy as np

from market_price.blend import REGIONS, WEIGHTS
from net_load.regime_study import _labels, solve


class RegimeTests(unittest.TestCase):
    def test_regime_minima_use_origin_normalizers_and_dominate_common_choice(self):
        windows = [
            [(False,r,3,2,4) for r in REGIONS]+[(True,r,8,4,12) for r in REGIONS],
            [(False,r,20,20,30) for r in REGIONS]+[(True,r,50,40,50) for r in REGIONS],
            [(None,r,70,10,70) for r in REGIONS]+[(True,r,90,80,90) for r in REGIONS],
        ]
        grid = 10
        anchor, answer = solve(windows, grid=grid)

        def risk(choice):
            return sum(
                WEIGHTS[r] / sum(y*y for _, region,y,_,_ in batch if region == r)
                * sum((Fraction(y-p)-Fraction(choice[regime],grid)*(q-p))**2
                      for regime,region,y,p,q in batch if region == r)
                for r in REGIONS for batch in windows
            )

        plain = {group:anchor for group in (False, True, None)}
        self.assertEqual(risk(plain), min(risk(dict.fromkeys(plain,k)) for k in range(grid+1)))
        answer[None] = anchor
        self.assertLessEqual(risk(answer), risk(plain))

    def test_missing_pressure_uses_common_group(self):
        self.assertEqual(_labels(np.array([0., 3., np.nan]), 1.0), [False, True, None])
