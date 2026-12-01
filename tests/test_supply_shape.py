from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest

import pandas as pd

from net_load.supply import attach_supply, write_supply


class SupplyTests(unittest.TestCase):
    def test_concentration_requires_nonnegative_observed_capacity(self):
        t = "1997/01/01 00:00:00"
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp)/"source.sqlite", Path(tmp)/"supply.parquet"
            with closing(sqlite3.connect(src)) as db, db:
                db.execute("CREATE TABLE Demand(region TEXT,time TEXT,demand REAL)")
                db.execute("CREATE TABLE Gen(region TEXT,time TEXT,type INTEGER,capacity REAL)")
                db.executemany("INSERT INTO Demand VALUES (?,?,1)", [("R1", t), ("R2",t)])
                db.executemany("INSERT INTO Gen VALUES (?,?,?,?)",
                               [("R1", t, 0, x) for x in [1.0, 3.0, None]]
                               + [("R2", t, 0, x) for x in [-1.0, 2.0]])
            write_supply(src, out)
            actual = attach_supply(pd.DataFrame({"region":["R1","R2"],"time":[t,t]}), out)
            self.assertEqual(actual.loc[0,"firm_concentration"], 0.625)
            self.assertAlmostEqual(actual.loc[0,"firm_missing_fraction"], 1/3)
            self.assertTrue(pd.isna(actual.loc[1,"firm_concentration"]))
            self.assertEqual(actual.loc[1,"firm_negative_fraction"], 0.5)
