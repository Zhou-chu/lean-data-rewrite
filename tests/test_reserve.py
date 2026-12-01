import unittest

import numpy as np
import pandas as pd

from market_price.blend import REGIONS
from net_load.reserve_study import add_reserve


class ReserveTests(unittest.TestCase):
    def test_system_margin_requires_all_regions_observed(self):
        full = pd.DataFrame({"region": list(REGIONS), "time": "1997/01/01 00:00:00",
                             "firm_capacity": [15., 12., 9., 11., 17.],
                             "net_exact": [11., 8., 10., 6., 22.]})
        incomplete = full.assign(time="1997/01/01 00:05:00")
        incomplete.loc[2, "net_exact"] = np.nan
        output = add_reserve(pd.concat([full, incomplete], ignore_index=True))
        reference = full["firm_capacity"].sum()-full["net_exact"].sum()
        self.assertEqual(output.loc[:4, "system_firm_minus_net"].tolist(), [reference]*5)
        self.assertAlmostEqual(output.loc[:4, "other_region_reserve"].iloc[2], reference+1)
        self.assertEqual(output.loc[:4, "lowest_area_reserve"].tolist(), [-5.]*5)
        self.assertTrue(output.loc[5:, "system_firm_minus_net"].isna().all())
        self.assertEqual(output.loc[5, "firm_minus_net"], 4.)
