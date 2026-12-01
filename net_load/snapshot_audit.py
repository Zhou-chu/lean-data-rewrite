"""Replay a controlled mixed revision on the official demo's final date."""
import argparse
import json
from pathlib import Path

from market_price.blend import REGIONS
from rewrite_lab.certify import write_json

from .snapshot import demo_window
from .store import Change, DemandChange, MAX_MICRO_MW, NetLoadStore, Snapshot


def _demo_patches(store, cutoff):
    rows = store.conn.execute("""
        WITH one_unit_per_stamp AS (
            SELECT o.region, o.stamp, o.unit, o.amount, d.amount AS demand
            FROM observations o JOIN demand d USING(region,stamp)
            WHERE o.stamp>=? AND o.amount IS NOT NULL AND d.amount IS NOT NULL
            QUALIFY row_number() OVER (PARTITION BY o.region,o.stamp ORDER BY o.unit)=1
        ), ranked AS (
            SELECT *, row_number() OVER (PARTITION BY region ORDER BY stamp,unit) AS rank
            FROM one_unit_per_stamp
        )
        SELECT region,stamp,unit,amount,demand FROM ranked
        WHERE rank IN (1,25,49,97) ORDER BY region,stamp
    """, [cutoff]).fetchall()
    if len(rows) != 4 * len(REGIONS):
        raise ValueError("the source lacks enough observed final-day values in every region")
    changes, demands = [], []
    for index, (region, stamp, unit, amount, demand) in enumerate(rows):
        unit_amount = None if index % 3 == 0 else min(MAX_MICRO_MW, amount + 20_000_000)
        revised_demand = min(MAX_MICRO_MW, max(-MAX_MICRO_MW, demand + round(.2 * demand) + 15_000_000))
        changes.append(Change(region, stamp, unit, Snapshot(amount), Snapshot(unit_amount)))
        demands.append(DemandChange(region, stamp, demand, revised_demand))
    return changes, demands


def run(input_db, receipt, context):
    source, start, cutoff, end = demo_window(input_db)
    with NetLoadStore(receipt=receipt, threads=1) as store:
        if store.route != "incremental":
            raise ValueError(store.reason)
        store.seed_from_sqlite(source, start, end, observations_before=cutoff)
        store.append_from_sqlite(source, cutoff, end, "observed-last-batch", 0)
        before = store.read(state_values=True)
        changes, demands = _demo_patches(store, cutoff)
        key = demands[0]
        inaccurate = key.before + (1 if key.before < MAX_MICRO_MW else -1)
        try:
            store.apply("controlled-mix", 1, changes,
                        demand_changes=[DemandChange(key.region, key.stamp, inaccurate, key.after)])
        except ValueError as error:
            if "before image" not in str(error):
                raise
        else:
            raise RuntimeError("invalid before image was accepted")
        if store.version != 1 or store.read(state_values=True) != before:
            raise RuntimeError("rejected transaction mutated the state")
        version = store.apply("controlled-mix", 1, changes, demand_changes=demands).version
        after = store.read(state_values=True)
        if after != store.read(reference=True, state_values=True):
            raise RuntimeError("incremental snapshot differs from full reference")
        if not store.apply("controlled-mix", 1, changes[::-1], demand_changes=demands[::-1]).replayed:
            raise RuntimeError("reordered retry was not idempotent")
        store.export_context(context, state_values=True, expected_version=version)
    delta = sum(old != new for old, new in zip(before, after, strict=True))
    return {"simulated_demand_edits": len(demands), "simulated_unit_edits": len(changes),
            "affected_snapshot_keys": delta, "official_demo_keys": len(after),
            "full_reference_matches": True, "bad_preimage_rolled_back": True,
            "retry_idempotent": True, "committed_export_version": version}


def main():
    parser = argparse.ArgumentParser(prog="python -m net_load.snapshot_audit")
    parser.add_argument("input_db", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    stats = run(args.input_db, args.receipt, args.context)
    write_json(args.out, stats)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
