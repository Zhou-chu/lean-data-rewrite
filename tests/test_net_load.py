from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from itertools import product
import json
from pathlib import Path
import random
import sqlite3
import subprocess
import sys
import tempfile
from threading import Barrier
import unittest
from unittest.mock import patch

import duckdb

from net_load.store import Change, DemandChange, Snapshot, NetLoadStore, MAX_MICRO_MW
from net_load.rule import NetLoadFamily
from net_load.features import augment, read_context, write_context
from rewrite_lab.certify import search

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

    def test_algebraically_redundant_literals_use_the_same_duckdb_type(self):
        family = NetLoadFamily()
        candidate = family.parse({**GOOD, "amount": "state - old + new + (16 - 16)"})
        self.assertIn("16::HUGEINT", candidate.amount.render(
            {"state": "state", "old": "old", "new": "new"}, hugeint_literals=True))
        self.assertEqual(family.check_adapter(candidate), 12)

    def test_duckdb_arithmetic_at_the_formal_aggregate_domain_edges(self):
        family = NetLoadFamily()
        candidate = family.parse({**GOOD, "amount": "(16 - 7) + (new + (state - old)) - 9"})
        compiled = candidate.amount.render(
            {"state": "state", "old": "old_value", "new": "new_value"}, hugeint_literals=True)
        cap = MAX_MICRO_MW * (2**63 - 1)
        with duckdb.connect() as db:
            for state, old, new in product((-cap, 0, cap), repeat=3):
                actual, = db.execute(f"""
                    SELECT {compiled} FROM (
                        SELECT ?::HUGEINT AS state, ?::HUGEINT AS old_value, ?::HUGEINT AS new_value
                    ) AS inputs
                """, [str(state), str(old), str(new)]).fetchone()
                self.assertEqual(actual, candidate.amount.evaluate(state, old, new))

    def test_provider_failure_is_checkpointed_and_consumes_an_attempt(self):
        history_seen = []
        observed = []

        def propose(request):
            history_seen.append([x["result"] for x in request["history"]])
            if not request["history"]:
                raise OSError("temporary proposer failure")
            return {**GOOD, "amount": "state + new"}

        trace, receipt = search(NetLoadFamily(), propose, 2,
                                on_attempt=lambda current: observed.append(current[-1]["result"]))
        self.assertIsNone(receipt)
        self.assertEqual(observed, ["proposer_failed", "counterexample"])
        self.assertEqual(history_seen, [[], ["proposer_failed"]])
        self.assertEqual(len(trace), 2)


class StoreTests(unittest.TestCase):
    def test_stale_receipt_falls_back_and_preserves_full_snapshot_semantics(self):
        proof = Path("examples/receipts/net-load.json")
        record = json.loads(proof.read_text(encoding="utf-8"))
        record["source_sha256"]["net_load/store.py"] = "0" * 64
        with tempfile.TemporaryDirectory() as tmp:
            stale = Path(tmp) / "stale.json"
            stale.write_text(json.dumps(record), encoding="utf-8")
            with NetLoadStore(receipt=stale, threads=1) as fallback:
                self.assertEqual(fallback.route, "full")
                self.assertIn("differs", fallback.reason)
                fallback.set_demand([("R1", T, 10)])
                fallback.apply("one", 0, [Change("R1", T, "unknown", None, P(None))])
                fallback.conn.execute("UPDATE renewable_stats SET observed=1, total=9")
                self.assertEqual(fallback.read(state_values=True), [("R1", T, None, 0, None, 10, 1)])
                self.assertEqual(fallback.read(state_values=True), fallback.read(reference=True, state_values=True))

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
                self.assertEqual(fast.read(state_values=True), scan.read(state_values=True))
                self.assertEqual(fast.read(state_values=True)[0][-1], [2, 2, 0][n])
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

    def test_old_derived_schema_is_rebuilt_without_losing_batch_history(self):
        patch = [Change("R1", T, "unknown", None, P(None)), Change("R1", T2, "zero", None, P(0))]
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "store.duckdb"
            with NetLoadStore(db, threads=1) as store:
                store.set_demand([("R1", T, 10), ("R1", T2, 20)])
                store.apply("seed-legacy", 0, patch)
                store.conn.execute("""
                    DROP TABLE renewable_stats;
                    CREATE TABLE renewable_stats(region VARCHAR, stamp TIMESTAMP,
                        total HUGEINT NOT NULL, observed HUGEINT NOT NULL CHECK (observed > 0),
                        PRIMARY KEY(region, stamp));
                    INSERT INTO renewable_stats SELECT region, stamp, sum(amount), count(amount)
                    FROM observations GROUP BY region, stamp HAVING count(amount) > 0;
                """)
            with NetLoadStore(db, threads=1) as store:
                self.assertEqual(store.version, 1)
                self.assertTrue(store.apply("seed-legacy", 0, patch[::-1]).replayed)
                self.assertEqual(store.read(state_values=True), [
                    ("R1", T, None, 0, None, 10, 1), ("R1", T2, 0, 1, 20, 20, 1),
                ])
                store.apply("delete-unknown", 1, [Change("R1", T, "unknown", P(None), None)])
                self.assertEqual(store.read(state_values=True)[0][-1], 0)
                self.assertEqual(store.read(state_values=True), store.read(reference=True, state_values=True))

    def test_joint_demand_and_renewable_revision_is_atomic(self):
        proof = Path("runs/net-load/receipt.json")
        if not proof.exists():
            self.skipTest("build the net-load receipt to run both routes")
        with NetLoadStore(receipt=proof) as store:
            self.assertEqual(store.route, "incremental")
            store.set_demand([("R1", T, 10), ("R1", T2, None)])
            change = Change("R1", T, "a", None, P(4))
            with self.assertRaisesRegex(ValueError, "demand before image"):
                store.apply("mixed", 0, [change], demand_changes=[DemandChange("R1", T, 40, 20)])
            self.assertEqual(store.version, 0)
            self.assertEqual(store.read()[0][3:], (0, None))
            store.apply("mixed", 0, [change], demand_changes=[DemandChange("R1", T, 10, 20)])
            self.assertEqual(store.read()[0][3:], (1, 16))
            self.assertEqual(store.read(), store.read(reference=True))
            with self.assertRaisesRegex(ValueError, "before image"):
                store.apply("bad-unit", 1, [Change("R1", T, "a", P(9), P(8))],
                            demand_changes=[DemandChange("R1", T, 20, 99)])
            self.assertEqual(store.version, 1)
            self.assertEqual(store.read()[0][3:], (1, 16))
            patched = [DemandChange("R1", T, 20, None), DemandChange("R1", T2, None, 0)]
            store.apply("demand-only", 1, [], demand_changes=patched)
            self.assertEqual(store.read()[0][3:], (1, None))
            self.assertTrue(store.apply("demand-only", 1, [],
                                       demand_changes=patched[::-1]).replayed)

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
                self.assertEqual(store.read(state_values=True), store.read(reference=True, state_values=True))
            path = Path(tmp) / "context.parquet"
            store.export_context(path)
            exported = read_context(path)
            self.assertEqual(len(exported), len(demand))
            self.assertEqual(list(exported["renewable_observed"]), [x[3] for x in store.read()])

    def test_stale_second_connection_cannot_overwrite_new_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "two-handles.duckdb"
            with NetLoadStore(db, threads=1) as first, NetLoadStore(db, threads=1) as second:
                first.set_demand([("R1", T, 10)])
                self.assertEqual(second.version, 0)
                first.apply("latest", 0, [Change("R1", T, "a", None, P(1))])
                with self.assertRaisesRegex(ValueError, "stale"):
                    second.apply("outdated", 0, [Change("R1", T, "b", None, P(2))])
                self.assertEqual(first.read(), second.read(reference=True))

    def test_simultaneous_cas_cannot_commit_two_versions_from_one_preimage(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "race.duckdb"
            candidate = NetLoadFamily.parse(GOOD)
            with (NetLoadStore(db, threads=1, _adapter_candidate=candidate) as first,
                  NetLoadStore(db, threads=1, _adapter_candidate=candidate) as second):
                first.set_demand([("R1", T, 10), ("R1", T2, 20)])
                ready = Barrier(2, timeout=20)

                def attempt(store, stamp, name):
                    original = store._refresh

                    def rendezvous(route):
                        original(route)
                        ready.wait()

                    with patch.object(store, "_refresh", rendezvous):
                        try:
                            return store.apply(name, 0, [Change("R1", stamp, name, None, P(2))])
                        except duckdb.TransactionException:
                            return None

                with ThreadPoolExecutor(max_workers=2) as pool:
                    a = pool.submit(attempt, first, T, "one")
                    b = pool.submit(attempt, second, T2, "two")
                    self.assertEqual(sum(result is not None for result in (a.result(), b.result())), 1)
                self.assertEqual(first.version, 1)
                self.assertEqual(sum(row[-1] for row in second.read(state_values=True)), 1)
                self.assertEqual(second.read(state_values=True), first.read(reference=True, state_values=True))

    def test_process_exit_before_commit_and_before_acknowledgement_is_recoverable(self):
        child = """
import os
import sys
from datetime import datetime
from net_load.store import Change, DemandChange, NetLoadStore, Snapshot

path, receipt, phase = sys.argv[1:]
stamp = datetime(1997, 1, 1)
with NetLoadStore(path, receipt=receipt, threads=1) as store:
    if store.route != 'incremental':
        raise ValueError(store.reason)
    if phase == 'before-commit':
        refresh = store._refresh
        def stop_after_refresh(route):
            refresh(route)
            os._exit(73)
        store._refresh = stop_after_refresh
    store.apply('interrupted', 1, [Change('R1', stamp, 'unit', Snapshot(2), Snapshot(None))],
                demand_changes=[DemandChange('R1', stamp, 10, 20)])
    os._exit(73)
"""
        receipt = Path("examples/receipts/net-load.json").resolve(strict=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "restartable.duckdb"
            with NetLoadStore(path, receipt=receipt, threads=1) as store:
                store.set_demand([("R1", T, 10)])
                store.apply("first", 0, [Change("R1", T, "unit", None, P(2))])
            for phase, expected in (("before-commit", 1), ("before-ack", 2)):
                run = subprocess.run([sys.executable, "-c", child, str(path), str(receipt), phase],
                                     capture_output=True, text=True)
                self.assertEqual(run.returncode, 73, run.stderr)
                with NetLoadStore(path, receipt=receipt, threads=1) as reopened:
                    self.assertEqual(reopened.version, expected)
                    state = reopened.read(state_values=True)
                    self.assertEqual(state, reopened.read(reference=True, state_values=True))
                    initial = ("R1", T, 2, 1, 8, 10, 1)
                    revised = ("R1", T, None, 0, None, 20, 1)
                    self.assertEqual(state, [initial if expected == 1 else revised])
                    if phase == "before-ack":
                        retry = reopened.apply("interrupted", 1, [Change("R1", T, "unit", P(2), P(None))],
                                               demand_changes=[DemandChange("R1", T, 10, 20)])
                        self.assertTrue(retry.replayed)
                        self.assertEqual(retry.version, 2)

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
            write_context(source, full, state_values=True)
            with NetLoadStore(threads=1) as store:
                store.seed_from_sqlite(source, T, datetime(1997, 1, 2))
                store.export_context(cached, state_values=True)
            order = ["time", "region"]
            first = read_context(full, authoritative=True).sort_values(order, ignore_index=True)
            second = read_context(cached, authoritative=True).sort_values(order, ignore_index=True)
            self.assertTrue(first.equals(second))
            self.assertEqual(int(first.iloc[0]["net_micro_mw"]), 11_100_000)
            self.assertEqual(first["net_micro_mw"].isna().tolist(), [False, True, True])
            self.assertEqual(first["renewable_unit_rows"].tolist(), [2, 1, 0])

    def test_corrected_snapshot_replaces_base_overlapping_features(self):
        import pandas as pd

        with tempfile.TemporaryDirectory() as tmp, NetLoadStore(threads=1) as store:
            store.set_demand([("R1", T, 20_000_000)])
            store.apply("corrected", 0, [Change("R1", T, "g", None, P(4_000_000))],
                        demand_changes=[DemandChange("R1", T, 20_000_000, 10_000_000)])
            exported = Path(tmp) / "revised.parquet"
            store.export_context(exported, state_values=True)
            frame = pd.DataFrame({
                "region": ["R1"], "time": ["1997/01/01 00:00:00"], "day": [pd.Timestamp(T)],
                "slot": [0], "demand": [20.0], "wind_proxy": [0.0], "net_demand": [20.0],
                "n_renewable": [0], "firm_capacity": [12.0],
            })
            result = augment(frame, read_context(exported, authoritative=True), authoritative=True)
            self.assertEqual(result.loc[0, ["demand", "wind_proxy", "net_demand", "net_load_ratio"]].tolist(),
                             [10., 4., 6., .5])
            self.assertEqual(result.loc[0, ["n_renewable", "n_renewable_capacity"]].tolist(), [1, 1])
            self.assertEqual(result.loc[0, ["system_demand", "system_net_demand"]].tolist(), [10., 6.])

    def test_snapshot_publish_keeps_previous_file_on_stale_request(self):
        with tempfile.TemporaryDirectory() as tmp, NetLoadStore(threads=1) as store:
            store.set_demand([("R1", T, 10)])
            path = Path(tmp) / "snapshot.parquet"
            self.assertEqual(store.export_context(path, expected_version=0), 0)
            original = path.read_bytes()
            store.apply("newer", 0, [Change("R1", T, "issued", None, P(2))])
            with self.assertRaisesRegex(ValueError, "stale version"):
                store.export_context(path, expected_version=0)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(store.export_context(path, expected_version=1), 1)
            self.assertEqual(read_context(path)["net_micro_mw"].tolist(), [8])
