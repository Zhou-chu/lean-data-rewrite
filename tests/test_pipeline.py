from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from market_price.benchmark import compare
from market_price.blend import REGIONS
from market_price.data import extract, read_features, write_features
from market_price.dispatch import choose
from market_price.rule import QuadraticFamily
from rewrite_lab.certify import search


class PipelineTests(unittest.TestCase):
    def test_sql_projection_is_invariant_to_bid_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tiny.db"
            t = "1997/01/01 00:00:00"
            with closing(sqlite3.connect(p)) as db, db:
                db.executescript("""
                    CREATE TABLE Demand(region TEXT, time TEXT, demand REAL);
                    CREATE TABLE Price(region TEXT, time TEXT, price REAL);
                    CREATE TABLE Gen(
                        DUID TEXT, type INTEGER, region TEXT, time TEXT,
                        capacity REAL, price_band_1 REAL
                    );
                """)
                db.execute("INSERT INTO Demand VALUES ('R1', ?, 23)", (t,))
                db.execute("INSERT INTO Demand VALUES ('R2', ?, 14)", (t,))
                db.execute("INSERT INTO Price VALUES ('R1', ?, -14)", (t,))
                db.execute("INSERT INTO Gen VALUES ('G1', 1, 'R1', ?, 5, 1000)", (t,))
                db.execute("INSERT INTO Gen VALUES ('G2', 1, 'R1', ?, NULL, 2000)", (t,))
                db.execute("INSERT INTO Gen VALUES ('G3', 0, 'R1', ?, 40, 3000)", (t,))
            a = extract(p, labels=True)
            with closing(sqlite3.connect(p)) as db, db:
                db.execute("UPDATE Gen SET price_band_1 = -5000")
            b = extract(p)
            self.assertTrue(a.drop(columns="price").equals(b))
            self.assertEqual(a.loc[0, "price"], -14)
            self.assertEqual(a.loc[0, "net_demand"], 18)
            self.assertEqual(a.loc[0, "n_renewable"], 2)
            self.assertEqual(a.loc[0, "n_renewable_capacity"], 1)
            self.assertTrue(a.loc[[1], "wind_proxy"].isna().all())
            out = Path(tmp) / "features.parquet"
            write_features(a, out)
            self.assertEqual(read_features(out).loc[0, "price"], -14)

    def test_schema_witness_and_fallback(self):
        family = QuadraticFamily()
        candidates = iter([{"rr": "injected text", "rd": 0, "dd": 1}, {"rr": 1, "rd": 0, "dd": 1}])
        history, receipt = search(family, lambda _: next(candidates), 2)
        self.assertIsNone(receipt)
        self.assertEqual([attempt["result"] for attempt in history], ["invalid_schema", "counterexample"])
        self.assertNotEqual(history[1]["witness"]["direct"], history[1]["witness"]["proposed"])
        rows = [(r, 3, 2, 4) for r in REGIONS]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "invalid.json"
            p.write_text(json.dumps({"candidate": {"rr": 1, "rd": -2, "dd": 1}}))
            decision = choose(rows, 3, p)
        self.assertEqual((decision.route, decision.k), ("row_scan", 1))
        self.assertIn("differs", decision.reason)

    def test_matching_receipt_and_binding_are_used_when_configured(self):
        p = Path("runs/replay/receipt.json")
        if not p.is_file():
            self.skipTest("run the Lean replay to enable this integration test")
        rows = [(r, 3, 2, 4) for r in REGIONS]
        fast, fallback = choose(rows, 3, p), choose(rows, 3)
        self.assertEqual((fast.route, fallback.route), ("moments", "row_scan"))
        self.assertEqual(fast.k, fallback.k)
        benchmark = compare(rows, 3, repeats=1, receipt_path=p)
        self.assertEqual(benchmark["winners"]["receipt_guarded_dispatch"], fallback.k)
        self.assertEqual(benchmark["winners"]["integer_row_scan"], 1)
        self.assertIn(benchmark["winners"]["numpy_row_scan_float64"], {1, 2})
