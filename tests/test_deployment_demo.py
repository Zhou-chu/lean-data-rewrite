from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

from market_price.blend import REGIONS
from market_price.data import KEYS, TIME_FORMAT, extract, write_features
from net_load.features import write_context
from net_load.snapshot import append_last_day
from net_load.source_audit import compare


def database_fixture(path, start, *, include_prices):
    demand, generation, prices = [], [], []
    for day in range(12):
        origin = start + timedelta(days=day)
        for slot in range(288):
            stamp = (origin + timedelta(minutes=5 * slot)).strftime(TIME_FORMAT)
            for region_index, region in enumerate(REGIONS):
                load = 70 + 3 * region_index + slot % 31 + day
                demand.append((region, stamp, load))
                generation.extend(((region, stamp, f"{region}-firm", 0, 150 + day),
                                   (region, stamp, f"{region}-renewable", 1, slot % 12)))
                prices.append((region, stamp, 10 + load / 5 + slot % 9))
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
            CREATE TABLE Demand(region TEXT, time TEXT, demand DOUBLE);
            CREATE TABLE Gen(region TEXT, time TEXT, duid TEXT, type INT, capacity DOUBLE);
        """)
        db.executemany("INSERT INTO Demand VALUES (?,?,?)", demand)
        db.executemany("INSERT INTO Gen VALUES (?,?,?,?,?)", generation)
        if include_prices:
            db.execute("CREATE TABLE Price(region TEXT, time TEXT, price DOUBLE)")
            db.executemany("INSERT INTO Price VALUES (?,?,?)", prices)
    return pd.DataFrame(demand, columns=[*KEYS, "unused_value"])[KEYS]


class ReleaseDeploymentTests(unittest.TestCase):
    def test_published_receipt_and_recipe_produce_an_official_shaped_forecast(self):
        receipt = Path("examples/receipts/net-load.json")
        recipe = Path("examples/forecast_selection.json")
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            training = root / "history.sqlite"
            issued = root / "issued.sqlite"
            database_fixture(training, datetime(1997, 1, 1), include_prices=True)
            keys = database_fixture(issued, datetime(1997, 2, 1), include_prices=False)
            features, historical = root / "history.parquet", root / "history-net.parquet"
            write_features(extract(training, labels=True, threads=1), features)
            write_context(training, historical)
            snapshot = root / "issued-net.parquet"
            outcome = append_last_day(issued, receipt, snapshot, state_values=True)
            self.assertEqual(outcome["appended_rows"], 1440)
            self.assertTrue(outcome["matched_full_recompute"])
            reference = compare(issued, snapshot)
            self.assertEqual(reference["comparison_keys"], 17280)
            self.assertEqual(reference["differing_rows"], 0)
            template, forecast = root / "template.csv", root / "forecast.csv"
            ordered = keys.iloc[::-1].reset_index(drop=True)
            ordered.to_csv(template, index=False)
            invocation = subprocess.run([
                sys.executable, "-m", "net_load.deployment", "predict",
                str(features), str(historical), str(issued), "--selection", str(recipe),
                "--test-context", str(snapshot), "--coherent-context", "--threads", "1",
                "--template", str(template), "--out", str(forecast),
            ], capture_output=True, text=True)
            self.assertEqual(invocation.returncode, 0, invocation.stderr or invocation.stdout)
            actual = pd.read_csv(forecast)
            self.assertEqual(list(actual.columns), [*KEYS, "price"])
            self.assertEqual(len(actual), 17280)
            pd.testing.assert_frame_equal(actual[KEYS], ordered)
            self.assertTrue(np.isfinite(actual["price"]).all())
