"""Build a training-only vocabulary of observable firm-capacity time series."""
import argparse
import json
from pathlib import Path

import duckdb
import pandas as pd

from market_price.data import KEYS, TIME_FORMAT
from rewrite_lab.certify import write_json

RANKS = 6
CUTOFF = "1996/10/01 00:00:00"
LEVELS = [f"firm_unit_{rank}_availability" for rank in range(1, RANKS+1)]


def fit_vocabulary(database, cutoff=CUTOFF):
    source = str(Path(database).resolve(strict=True))
    with duckdb.connect(config={"threads": 2, "memory_limit": "2GB"}) as conn:
        rows = conn.execute("""
            WITH source AS (
                SELECT region, time, duid, capacity FROM sqlite_scan(?, 'Gen')
                WHERE type=0 AND time<? AND duid IS NOT NULL AND isfinite(capacity) AND capacity>=0
            ), stats AS (
                SELECT region, duid, max(capacity) AS scale, stddev_pop(capacity) AS spread
                FROM source GROUP BY region, duid
                HAVING count(DISTINCT time) >= 288 AND max(capacity)>0
            ), ranked AS (
                SELECT *, row_number() OVER (PARTITION BY region ORDER BY spread DESC, scale DESC, duid) AS rank
                FROM stats
            )
            SELECT region, duid, rank, scale FROM ranked WHERE rank<=? ORDER BY region, rank
        """, [source, cutoff, RANKS]).fetchall()
    if not rows:
        raise ValueError("no usable firm units precede the vocabulary cutoff")
    return {"trained_before": cutoff, "units": [list(row) for row in rows]}


def export_units(database, vocabulary, output):
    source = str(Path(database).resolve(strict=True))
    manifest = pd.DataFrame(vocabulary["units"], columns=["region", "duid", "rank", "scale"])
    with duckdb.connect(config={"threads": 2, "memory_limit": "2GB"}) as conn:
        conn.register("selected_units", manifest)
        conn.execute("""
            CREATE TEMP TABLE unit_series AS
            SELECT g.region, g.time, s.rank,
                   CASE WHEN isfinite(g.capacity) AND g.capacity>=0 THEN g.capacity/s.scale END AS availability
            FROM sqlite_scan(?, 'Gen') g
            JOIN selected_units s ON g.region=s.region AND g.duid=s.duid
            WHERE g.type=0
        """, [source])
        if conn.execute("""SELECT 1 FROM unit_series
                           GROUP BY region,time,rank HAVING count(*)<>1 LIMIT 1""").fetchone():
            raise ValueError("duplicate firm unit in an issued snapshot")
        capacities = ", ".join(f"max(availability) FILTER (WHERE rank={i}) AS {name}"
                               for i, name in enumerate(LEVELS, 1))
        conn.execute(f"""
            COPY (SELECT region, time, {capacities} FROM unit_series GROUP BY region,time)
            TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
        """, [str(output)])


def attach_units(frame, path):
    with duckdb.connect() as conn:
        unit = conn.execute("SELECT * FROM read_parquet(?)", [str(path)]).fetchdf()
    return frame.merge(unit, on=KEYS, how="left", validate="one_to_one")


def add_ramps(frame):
    out = frame.copy()
    times = pd.to_datetime(out["time"], format=TIME_FORMAT)
    region = out["region"]
    indexed = out[LEVELS].set_axis(pd.MultiIndex.from_arrays([region, times]))
    want = times - pd.Timedelta(minutes=30)
    earlier = indexed.reindex(pd.MultiIndex.from_arrays([region, want])).reset_index(drop=True)
    same_day = times.dt.normalize().eq(want.dt.normalize())
    for name in LEVELS:
        out[name+"_ramp30"] = (out[name] - earlier[name].to_numpy()).where(same_day)
    return out


def main():
    p = argparse.ArgumentParser(prog="python -m net_load.firm_units")
    p.add_argument("database", type=Path)
    p.add_argument("--vocabulary", type=Path, required=True)
    p.add_argument("--fit-vocabulary", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.fit_vocabulary:
        vocabulary = fit_vocabulary(a.database)
        write_json(a.vocabulary, vocabulary)
    else:
        vocabulary = json.loads(a.vocabulary.read_text(encoding="utf-8"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    export_units(a.database, vocabulary, a.out)
    print(json.dumps({"vocabulary_size": len(vocabulary["units"]), "cutoff": vocabulary["trained_before"]}))


if __name__ == "__main__":
    main()
