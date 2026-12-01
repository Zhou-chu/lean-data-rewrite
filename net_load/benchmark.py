"""End-to-end transaction benchmark on a SQLite source slice."""
from contextlib import ExitStack
from pathlib import Path
import shutil
from statistics import median
import tempfile
from time import perf_counter

from .store import Change, NetLoadStore, Snapshot


def discovery_profile(report):
    """Only share the footprint and reference-path measurements with the proposer."""
    return {
        "full_reference": "group every renewable observation by demand key after each revision",
        "initial_observations": report["source_rows"],
        "demand_keys": report["demand_rows"],
        "sampled_full_refresh": {
            size: {"patched_unit_rows": int(size), "median_seconds": paths["full"]["median_seconds"]}
            for size, paths in report["sizes"].items()
        },
        "update_sample": "simulated late revisions on a real slice",
    }


def _batches(store, sizes, repeats):
    rows = store.conn.execute("""
      SELECT region, stamp, unit, amount
      FROM observations ORDER BY hash(region, stamp, unit), region, stamp, unit LIMIT ?
    """, [sum(sizes)*repeats]).fetchall()
    if len(rows) < sum(sizes)*repeats:
        raise ValueError("seed interval is too small for disjoint benchmark patches")
    offset = 0
    for size in sizes:
        for rep in range(repeats):
            batch = []
            for i, (r, stamp, unit, amount) in enumerate(rows[offset:offset+size]):
                revised = (amount or 0) - 250000
                after = None if i % 11 == 1 else Snapshot(None if i % 7 == 2 else revised)
                batch.append(Change(r, stamp, unit, Snapshot(amount), after))
            offset += size
            yield size, rep, batch


def run_benchmark(db, start, end, receipt, sizes, repeats=3, threads=4, scratch=None):
    names = ("incremental", "scoped", "full")
    if repeats < 1 or any(size < 1 for size in sizes) or len(sizes) != len(set(sizes)):
        raise ValueError("use positive, distinct batch sizes and positive repeats")
    with tempfile.TemporaryDirectory(dir=scratch, prefix="net-load-") as local:
        seed = Path(local) / "seed.duckdb"
        build_start = perf_counter()
        with NetLoadStore(seed, threads=threads) as store:
            store.seed_from_sqlite(db, start, end)
            source_rows = store.conn.execute("SELECT count(*) FROM observations").fetchone()[0]
            demand_rows = store.conn.execute("SELECT count(*) FROM demand").fetchone()[0]
            batches = list(_batches(store, sizes, repeats))
            store.conn.execute("CHECKPOINT")
        bootstrap_seconds = perf_counter() - build_start
        with ExitStack() as stack:
            stores = {}
            for name in names:
                path = Path(local) / f"{name}.duckdb"
                shutil.copy2(seed, path)
                stores[name] = stack.enter_context(NetLoadStore(
                    path, receipt=receipt if name == "incremental" else None, threads=threads
                ))
            if stores["incremental"].route != "incremental":
                raise ValueError(stores["incremental"].reason)
            samples = {size: {name: [] for name in names} for size in sizes}
            for version, (size, rep, rows) in enumerate(batches):
                batch_id = f"size={size}/repeat={rep}"
                cursor = version % len(names)
                for name in names[cursor:]+names[:cursor]:
                    begin = perf_counter()
                    stores[name]._apply(batch_id, version, rows, name)
                    samples[size][name].append(perf_counter()-begin)
                baseline = stores["full"].read(reference=True, state_values=True)
                if any(store.read(state_values=True) != baseline for store in stores.values()):
                    raise RuntimeError(f"end-to-end differential check failed at {batch_id}")
    return {
        "source_rows": source_rows, "demand_rows": demand_rows, "threads": threads,
        "window": [start.isoformat(), end.isoformat()], "setup_seconds": bootstrap_seconds,
        "matches_at_every_revision": True,
        "checks_physical_unit_count": True,
        "transactions_per_route": len(batches),
        "scoped_baseline": "reaggregate from authoritative observations restricted to touched keys",
        "incremental_route": "compiled proof receipt with before/after aggregate",
        "timing_scope": "resident persistent DuckDB transactions including stage, before-image validation, database mutations and summary write. Equality audit and bootstrap excluded.",
        "sizes": {size: {name: {"raw_seconds": timings, "median_seconds": median(timings)}
                         for name, timings in paths.items()} for size, paths in samples.items()},
    }
