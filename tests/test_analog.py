import unittest

import numpy as np
import pandas as pd

from net_load.analog_study import SIGNALS, analogue_predictions


class AnalogTests(unittest.TestCase):
    def test_selects_matching_history_and_keeps_requested_slot_order(self):
        def day(date, signature, price):
            rows = pd.DataFrame({"day": [pd.Timestamp(date)]*288,
                                 "region": ["R1"]*288, "slot": list(range(288)),
                                 "price": np.arange(288)+price})
            for field in SIGNALS:
                rows[field] = signature
            return rows

        train = pd.concat([day("1997-01-01", 1, 0), day("1997-01-02", 7, 100)], ignore_index=True)
        target = day("1997-01-08", 7, 5000).iloc[::-1]
        forecasts = analogue_predictions(train, target, (1,))
        np.testing.assert_array_equal(forecasts[1], 100+target["slot"].to_numpy())
