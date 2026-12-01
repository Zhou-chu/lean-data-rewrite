"""Exercise a real append, then export the exact context for a forecast."""
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
import sqlite3

from .store import NetLoadStore


def demo_window(sqlite_path):
    source = Path(sqlite_path).resolve(strict=True)
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as db:
        first, last = db.execute("SELECT min(time),max(time) FROM Demand").fetchone()
    if first is None or last is None:
        raise ValueError("demand has no keys")
    start, cutoff = (datetime.strptime(x[:10], "%Y/%m/%d") for x in (first, last))
    return source, start, cutoff, cutoff + timedelta(days=1)


def append_last_day(sqlite_path, receipt, output, *, state_values=False):
    source, start, cutoff, end = demo_window(sqlite_path)
    with NetLoadStore(receipt=receipt) as store:
        if store.route != "incremental":
            raise ValueError(store.reason)
        store.seed_from_sqlite(source, start, end, observations_before=cutoff)
        before = store.conn.execute("SELECT count(*) FROM observations").fetchone()[0]
        applied = store.append_from_sqlite(source, cutoff, end, "append-last-day", 0)
        refreshed = store.read(state_values=state_values)
        if refreshed != store.read(reference=True, state_values=state_values):
            raise RuntimeError("appended snapshot differs from full reference")
        after = store.conn.execute("SELECT count(*) FROM observations").fetchone()[0]
        store.export_context(output, state_values=state_values, expected_version=applied.version)
    return {"route": "incremental", "version": applied.version, "appended_rows": after-before,
            "context_keys": len(refreshed), "matched_full_recompute": True}
