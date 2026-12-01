from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest

import duckdb
import numpy as np

from net_load.bid_auxiliary import OFFER_COLUMNS, observed_proxy, write_offer_context


class OfferEnvelopeTests(unittest.TestCase):
    def test_capacity_clipping_is_applied_per_unit_in_static_projection(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            source, output = root/"offers.sqlite", root/"offers.parquet"
            prices = ", ".join(f"price_band_{i} DOUBLE" for i in range(1, 11))
            volumes = ", ".join(f"volume_band_{i} DOUBLE" for i in range(1, 11))
            with closing(sqlite3.connect(source)) as db, db:
                db.execute(f"CREATE TABLE Gen(region TEXT, time TEXT, type INT, capacity DOUBLE, {prices}, {volumes})")
                db.executemany("""
                    INSERT INTO Gen(region,time,type,capacity,price_band_1,volume_band_1,price_band_2,volume_band_2)
                    VALUES ('R1','1997/01/01 00:00:00',?,?,?,?,?,?)
                """, [(0, 5, -10, 9, 50, 3), (0, 12, 30, 6, 300, 9), (1, 10, -99, 10, 80, 0)])
            write_offer_context(source, output)
            with duckdb.connect() as conn:
                row = conn.execute(f"SELECT {','.join(OFFER_COLUMNS)} FROM read_parquet(?)", [str(output)]).fetchone()
            self.assertEqual(row, (0, 5, 11, 11, 11, 17))

    def test_proxy_uses_first_crossing_and_rejects_decreasing_input(self):
        curve = np.tile([0, 5, 11, 11, 11, 17], (3, 1))
        predicted = observed_proxy([5, 8, 20], curve)
        np.testing.assert_allclose(predicted[:2], [0, 20])
        self.assertTrue(np.isnan(predicted[-1]))
        with self.assertRaisesRegex(ValueError, "nondecreasing"):
            observed_proxy([2], [[1, 0, 5, 8, 10, 12]])


if __name__ == "__main__":
    unittest.main()
