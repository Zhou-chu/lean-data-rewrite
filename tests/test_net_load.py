from contextlib import closing
from datetime import datetime
from pathlib import Path
import random
import sqlite3
import tempfile
import unittest

from net_load.store import Change, Snapshot, NetLoadStore
from net_load.rule import NetLoadFamily
from net_load.features import augment, read_context, write_context

T = datetime(1997, 1, 1, 0, 0)
T2 = datetime(1997, 1, 1, 0, 5)
P = Snapshot
GOOD = {"amount": "state - old + new", "coverage": "state - old + new",
        "missing": "observed == 0"}


class ProposalTests(unittest.TestCase):
    def test_wrong_update_returns_witness_and_good_rule_passes(self):
        family = NetLoadFamily()
        wrong = {**GOOD, "coverage": "state + new"}
        witness = family.counterexample(family.parse(wrong))
        self.assertIsNotNone(witness)
        self.assertNotEqual(witness["reference"], witness["proposal"])
        self.assertIsNone(family.counterexample(family.parse(GOOD)))

    def test_grammar_rejects_sql(self):
        with self.assertRaises(ValueError):
            NetLoadFamily.parse({**GOOD, "amount": "read_csv('anything')"})


class StoreTests(unittest.TestCase):
    def test_revisions_null_retry_and_missing_receipt(self):
        proof = Path("runs/net-load/receipt.json")
        if not proof.exists():
            self.skipTest("build the net-load receipt to run both routes")
        cases = [
            [Change("R1", T, "a", None, P(0)), Change("R1", T, "b", None, P(None))],
            [Change("R1", T, "a", P(0), P(-12)), Change("R1", T, "b", P(None), P(12))],
            [Change("R1", T, "a", P(-12), None), Change("R1", T, "b", P(12), None)],
        ]
        with NetLoadStore(receipt=proof) as fast, NetLoadStore() as scan:
            for store in (fast, scan):
                store.set_demand([("R1", T, 50), ("R1", T2, 50)])
            for n, patch in enumerate(cases):
                for store in (fast, scan):
                    out = store.apply(f"b{n}", n, patch)
                    self.assertEqual(out.version, n+1)
                    self.assertTrue(store.apply(f"b{n}", n, list(reversed(patch))).replayed)
                self.assertEqual(fast.read(), scan.read())
                self.assertEqual(fast.read()[0][3:], [(1, 50), (2, 50), (0, None)][n])
            self.assertEqual((fast.route, scan.route), ("incremental", "full"))
            self.assertEqual(fast.read()[1][3:], (0, None))

    def test_cas_before_image_and_atomic_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "store.duckdb"
            with NetLoadStore(db) as store:
                store.set_demand([("R1", T, 10)])
                store.apply("first", 0, [Change("R1", T, "a", None, P(1))])
                self.assertTrue(store.apply("first", 0, [Change("R1", T, "a", None, P(1))]).replayed)
                with self.assertRaisesRegex(ValueError, "batch id"):
                    store.apply("first", 0, [])
                with self.assertRaisesRegex(ValueError, "version"):
                    store.apply("stale", 0, [])
                with self.assertRaisesRegex(ValueError, "before image"):
                    store.apply("bad", 1, [Change("R1", T, "b", None, P(2)),
                                                   Change("R1", T, "a", P(100), None)])
                self.assertEqual(store.read()[0][3:], (1, 9))
            with NetLoadStore(db) as reopened:
                self.assertEqual(reopened.version, 1)
                self.assertEqual(reopened.read()[0][3:], (1, 9))

    def test_seeded_multikey_revision_stress_and_snapshot_export(self):
        proof = Path("runs/net-load/receipt.json")
        if not proof.exists():
            self.skipTest("build the net-load receipt to run both routes")
        rng = random.Random(20261202)
        demand = [(r, t, 10) for r in ("R1", "R2") for t in (T, T2)]
        keys = [(r, t, str(unit)) for r, t, _ in demand for unit in range(8)]
        snapshots = {}
        options = (None, P(None), P(0), P(5), P(-5))
        with tempfile.TemporaryDirectory() as tmp, NetLoadStore(receipt=proof, threads=1) as store:
            self.assertEqual(store.route, "incremental")
            store.set_demand(demand)
            for version in range(20):
                patch = []
                for key in rng.sample(keys, 8):
                    old, new = snapshots.get(key), rng.choice(options)
                    if old is not None or new is not None:
                        patch.append(Change(*key, old, new))
                        snapshots[key] = new
                store.apply(str(version), version, patch)
                self.assertEqual(store.read(), store.read(reference=True))
            path = Path(tmp) / "context.parquet"
            store.export_context(path)
            exported = read_context(path)
            self.assertEqual(len(exported), len(demand))
            self.assertEqual(list(exported["renewable_observed"]), [x[3] for x in store.read()])

    def test_context_does_not_borrow_across_midnight_or_gaps(self):
        import pandas as pd

        times = ["1997/01/01 23:55:00", "1997/01/02 00:00:00", "1997/01/02 00:05:00",
                 "1997/01/02 00:15:00"]
        stamps = pd.to_datetime(times)
        frame = pd.DataFrame({
            "region": ["R1"]*4, "time": times, "day": stamps.normalize(), "slot": [287, 0, 1, 3],
            "n_renewable": [2]*4, "firm_capacity": [10.0]*4,
        })
        context = pd.DataFrame({
            "region": ["R1"]*4, "time": times,
            "renewable_micro_mw": [0]*4, "renewable_observed": [1]*4,
            "net_micro_mw": [0, 1000000, 3000000, 4000000],
        })
        features = augment(frame, context)
        self.assertEqual(features["net_ramp_5"].isna().tolist(), [True, True, False, True])
        self.assertEqual(features.loc[2, "net_ramp_5"], 2)
        self.assertTrue(features["net_day_anomaly"].isna().all())

    def test_sqlite_context_agrees_with_seeded_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "forecast.sqlite"
            with closing(sqlite3.connect(source)) as db, db:
                db.executescript("""
                  CREATE TABLE Demand(region TEXT, time TEXT, demand REAL);
                  CREATE TABLE Gen(DUID TEXT, type INTEGER, region TEXT, time TEXT, capacity REAL);
                  INSERT INTO Demand VALUES ('R1','1997/01/01 00:00:00',11.1),
                    ('R1','1997/01/01 00:05:00',10), ('R2','1997/01/01 00:00:00',NULL);
                  INSERT INTO Gen VALUES ('G1',1,'R1','1997/01/01 00:00:00',0),
                    ('G2',1,'R1','1997/01/01 00:00:00',NULL),
                    ('G3',0,'R1','1997/01/01 00:05:00',9),
                    ('G4',1,'R2','1997/01/01 00:00:00',1.1111114);
                """)
            full, cached = root / "full.parquet", root / "cached.parquet"
            write_context(source, full)
            with NetLoadStore(threads=1) as store:
                store.seed_from_sqlite(source, T, datetime(1997, 1, 2))
                store.export_context(cached)
            order = ["time", "region"]
            first = read_context(full).sort_values(order, ignore_index=True)
            second = read_context(cached).sort_values(order, ignore_index=True)
            self.assertTrue(first.equals(second))
            self.assertEqual(int(first.iloc[0]["net_micro_mw"]), 11_100_000)
            self.assertEqual(first["net_micro_mw"].isna().tolist(), [False, True, True])
