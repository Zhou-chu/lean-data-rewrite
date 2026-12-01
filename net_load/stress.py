"""Exercise proof-bound transactions under valid, replayed and rejected batches."""
import argparse
from datetime import datetime, timedelta
from pathlib import Path
import random
import tempfile

from market_price.blend import REGIONS
from rewrite_lab.certify import write_json

from .store import Change, DemandChange, NetLoadStore, Snapshot, MAX_MICRO_MW


def _expected(keys, supplies, demands):
    by_key = {key: [] for key in keys}
    for (r, stamp, _), row in supplies.items():
        if row is not None:
            by_key[r, stamp].append(row.amount)
    output = []
    for r, stamp in sorted(keys, key=lambda key: (key[1], key[0])):
        present = by_key[r, stamp]
        known = [value for value in present if value is not None]
        total = sum(known) if known else None
        demand = demands[r, stamp]
        net = demand - total if demand is not None and total is not None else None
        output.append((r, stamp, total, len(known), net, demand, len(present)))
    return output


def run_stress(receipt, steps, seed):
    rng = random.Random(seed)
    origin = datetime(1997, 1, 1)
    keys = [(r, origin+timedelta(minutes=5*m)) for r in REGIONS for m in range(8)]
    units = [(*key, str(unit)) for key in keys for unit in range(12)]
    supplies = {}
    values = (None, 0, 1, -1, MAX_MICRO_MW, -MAX_MICRO_MW, 35, 84)
    demands = {key: rng.choice(values) for key in keys}
    replayed = rejected = demand_changes = 0

    with tempfile.TemporaryDirectory(prefix="net-load-audit-") as root:
        loc = Path(root) / "incremental.duckdb"
        with NetLoadStore(loc, receipt=receipt, threads=1) as initial:
            if initial.route != "incremental":
                raise ValueError(initial.reason)
            initial.set_demand([(*key, amount) for key, amount in demands.items()])
        for start in range(0, steps, 16):
            with NetLoadStore(loc, receipt=receipt, threads=1) as store:
                if store.version != start or store.route != "incremental":
                    raise RuntimeError("reopened snapshot lost its expected revision")
                for step in range(start, min(steps, start+16)):
                    patch = []
                    changes = []
                    for key in rng.sample(units, rng.randrange(1, 20)):
                        previous = supplies.get(key)
                        revised = None if rng.random() < .3 else Snapshot(rng.choice(values))
                        if previous is not None or revised is not None:
                            patch.append(Change(*key, previous, revised))
                        supplies[key] = revised
                    for key in rng.sample(keys, rng.randrange(0, 5)):
                        next_demand = rng.choice(values)
                        changes.append(DemandChange(*key, demands[key], next_demand))
                        demands[key] = next_demand
                        demand_changes += 1
                    name = f"valid-{step}"
                    if step % 5 == 0:
                        before = store.read(state_values=True)
                        test_key = keys[step % len(keys)]
                        invalid = DemandChange(*test_key, MAX_MICRO_MW-1, 0)
                        try:
                            store.apply(name, step, patch, demand_changes=[invalid])
                        except ValueError as error:
                            if "before image" not in str(error):
                                raise
                        else:
                            raise RuntimeError("bad before-image committed unexpectedly")
                        if store.version != step or store.read(state_values=True) != before:
                            raise RuntimeError("rejected transaction mutated the snapshot")
                        rejected += 1
                    store.apply(name, step, patch, demand_changes=changes)
                    state = store.read(state_values=True)
                    if (state != store.read(reference=True, state_values=True)
                            or state != _expected(keys, supplies, demands)):
                        raise RuntimeError(f"reference differs at revision {step}")
                    if step % 3 == 0:
                        latest = store.apply(name, step, list(reversed(patch)),
                                             demand_changes=list(reversed(changes)))
                        if not latest.replayed or latest.version != step + 1 or store.version != step+1:
                            raise RuntimeError("replay was not idempotent")
                        replayed += 1
    return {"seed": seed, "committed": steps, "checked_retries": replayed,
            "rejected_preimages": rejected, "demand_corrections": demand_changes,
            "reopenings": (steps+15)//16, "matches_reference": True,
            "matches_independent_interpreter": True, "includes_physical_unit_count": True}


def main():
    parser = argparse.ArgumentParser(prog="python -m net_load.stress")
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--steps", type=int, default=320)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    report = run_stress(args.receipt, args.steps, args.seed)
    write_json(args.out, report)
    print(report)


if __name__ == "__main__":
    main()
