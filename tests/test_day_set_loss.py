from itertools import combinations
import unittest

import numpy as np

from market_price.blend import REGIONS, WEIGHTS
from net_load.exhaustive import expected_loss, expected_weights


class DaySetLossTests(unittest.TestCase):
    def test_half_partition_matches_bruteforce_for_all_sizes(self):
        energy = np.arange(30).reshape(6,5)+1.
        errors = np.arange(30).reshape(6,5)[::-1]+2.
        weights = np.asarray([float(WEIGHTS[r]) for r in REGIONS])
        for k in range(1,7):
            subsets = [list(ids) for ids in combinations(range(6), k)]
            plain = np.mean([(errors[ids].sum(axis=0)/energy[ids].sum(axis=0))@weights
                             for ids in subsets])
            out, total = expected_loss(energy, errors, k, chunk=1)
            self.assertEqual(total, len(subsets))
            self.assertAlmostEqual(out, plain, places=13)
            factored, factored_total = expected_weights(energy, k, chunk=1)
            self.assertEqual(factored_total, total)
            self.assertAlmostEqual(float(np.sum(factored*errors)), plain, places=13)
            self.assertAlmostEqual(float(np.sum(factored*energy)), 1, places=13)

    def test_rejects_zero_energy_subset(self):
        days = np.zeros((3, len(REGIONS)))
        days[0,:] = 1
        with self.assertRaisesRegex(ValueError, "zero price energy"):
            expected_loss(days, np.ones_like(days), 2)
