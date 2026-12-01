import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from market_price.blend import REGIONS, WEIGHTS
from market_price.models import squared_loss_weights
from net_load.deployment import BASELINE, confirmed_variant, proposal_recipes
from net_load.window_risk import subset_risks


class WindowRiskTests(unittest.TestCase):
    def test_known_loss_and_paired_reproducibility(self):
        frame = pd.DataFrame([(pd.Timestamp(f"1997-01-{i+1:02d}"), r, i+2.0)
                              for r in REGIONS for i in range(13)],
                             columns=["day","region","price"])
        values = frame["price"].to_numpy()
        scores = subset_risks(frame, {"perfect": values, "zero": np.zeros_like(values)}, draws=20)
        np.testing.assert_array_equal(scores["perfect"], np.zeros(20))
        np.testing.assert_allclose(scores["zero"], np.ones(20))
        again = subset_risks(frame, {"imperfect": values-1}, draws=20, seed=9)
        repeat = subset_risks(frame, {"imperfect": values-1}, draws=20, seed=9)
        np.testing.assert_array_equal(again["imperfect"], repeat["imperfect"])

    def test_weighted_training_objective_matches_course_ratio_up_to_scale(self):
        frame = pd.DataFrame([("R1", 3.0), ("R1", -4.0), ("R2", 1.0), ("R2", 2.0)],
                             columns=["region", "price"])
        multipliers = np.array([1., .5, .5, 1.])
        error = np.array([2., -1., 1., 3.])
        weights = squared_loss_weights(frame, multipliers)
        raw = np.empty(4)
        for region in ("R1", "R2"):
            mask = frame["region"].eq(region).to_numpy()
            energy = np.dot(multipliers[mask], frame.loc[mask, "price"]**2)
            raw[mask] = float(WEIGHTS[region]) * multipliers[mask] / energy
        self.assertAlmostEqual(np.average(error**2, weights=weights),
                               np.dot(error**2, raw) / raw.sum())

    def test_deployment_recipes_read_only_development_choices(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "boosting_loss.json").write_text(json.dumps({
                "chosen_by_development_loss": "net_shape_equal_mix",
                "assessment": {"reordered_results": ["net_shape_catboost"]},
            }), encoding="utf-8")
            (root / "supply_loss.json").write_text(json.dumps({
                "chosen_by_development_loss": "net_shape_supply_120d",
            }), encoding="utf-8")
            recipes = proposal_recipes(root)
            self.assertEqual(list(recipes), [BASELINE, "boosting"])
            self.assertEqual(recipes["boosting"]["variant"], "net_shape_equal_mix")
            self.assertIn("supply", proposal_recipes(root, include_supply=True))

    def test_deployment_requires_average_loss_gain_on_confirmation(self):
        def fold(base, candidate):
            return {"subsets": {BASELINE: {"mean_loss": base}, "candidate": {"mean_loss": candidate}}}
        data = {"chosen_by_development_loss": "candidate",
                "assessment": {"A": fold(.1, .4), "B": fold(.4, .3)}}
        self.assertEqual(confirmed_variant(data)[0], BASELINE)
        data["assessment"]["A"] = fold(.1, .11)
        self.assertEqual(confirmed_variant(data)[0], "candidate")
