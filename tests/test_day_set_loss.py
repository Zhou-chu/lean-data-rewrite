from itertools import combinations
import unittest

import numpy as np
import pandas as pd

from market_price.blend import REGIONS, WEIGHTS
from market_price.models import squared_loss_weights
from net_load.day_risk import expected_course_score, expected_loss, expected_weights, sampled_weights
from net_load.metric_fit import historical_weights
from net_load.subset_blend import calibration_moments, ratio


class DaySetLossTests(unittest.TestCase):
    def test_half_partition_matches_bruteforce_for_all_sizes(self):
        energy = np.arange(30).reshape(6,5)+1.
        errors = np.arange(30).reshape(6,5)[::-1]+2.
        weights = np.asarray([float(WEIGHTS[r]) for r in REGIONS])
        for k in range(1,7):
            subsets = [list(ids) for ids in combinations(range(6), k)]
            direct_losses = [(errors[ids].sum(axis=0)/energy[ids].sum(axis=0))@weights
                             for ids in subsets]
            plain = np.mean(direct_losses)
            out, total = expected_loss(energy, errors, k, chunk=1)
            self.assertEqual(total, len(subsets))
            self.assertAlmostEqual(out, plain, places=13)
            factored, factored_total = expected_weights(energy, k, chunk=1)
            self.assertEqual(factored_total, total)
            self.assertAlmostEqual(float(np.sum(factored*errors)), plain, places=13)
            self.assertAlmostEqual(float(np.sum(factored*energy)), 1, places=13)
            scores = 1/(1+np.sqrt(direct_losses))
            self.assertAlmostEqual(expected_course_score(energy, errors, k, chunk=1), np.mean(scores), places=13)

    def test_rejects_zero_energy_subset(self):
        days = np.zeros((3, len(REGIONS)))
        days[0,:] = 1
        with self.assertRaisesRegex(ValueError, "zero price energy"):
            expected_loss(days, np.ones_like(days), 2)

    def test_one_possible_date_set_matches_original_training_weights(self):
        days = pd.date_range("1997-09-01", periods=12)
        fit = pd.MultiIndex.from_product([days, REGIONS, range(288)], names=["day", "region", "slot"]).to_frame(index=False)
        fit["price"] = (fit["slot"]+1) * fit["region"].map({r:i+1 for i, r in enumerate(REGIONS)})
        np.testing.assert_allclose(historical_weights(fit), squared_loss_weights(fit), rtol=1e-12)

    def test_subset_calibration_finds_shared_weight_with_known_residual(self):
        days = pd.date_range("1997-09-01", periods=13)
        fold = pd.MultiIndex.from_product([days, REGIONS], names=["day", "region"]).to_frame(index=False)
        y = np.arange(len(fold), dtype=float)+1
        fold["price"] = y
        near, far = y-.5, y+1.5
        self.assertAlmostEqual(ratio([calibration_moments(fold, near, far)]), .25, places=13)

    def test_sampled_weights_keep_the_score_identity_on_each_finite_sample(self):
        energy = np.arange(30, dtype=float).reshape(6, 5)+1
        first = sampled_weights(energy, 3, draws=21, seed=204)
        second = sampled_weights(energy, 3, draws=21, seed=204)
        np.testing.assert_array_equal(first, second)
        self.assertAlmostEqual(float(np.sum(first*energy)), 1, places=13)
