"""Project the inference-time SQLite schema, then aggregate in DuckDB."""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .blend import REGIONS

TIME_FORMAT = "%Y/%m/%d %H:%M:%S"
KEYS = ["region", "time"]
CALENDAR = ["region_id", "slot", "weekday", "month"]
LOAD = CALENDAR + ["demand", "system_demand", "observed_demands"]
FEATURES = LOAD + [
    "wind_proxy", "firm_capacity", "net_demand", "net_load_ratio", "n_renewable",
    "n_firm", "n_renewable_capacity", "n_firm_capacity", "system_net_demand",
    "observed_net_demands",
]

FEATURE_SQL = """
WITH demand AS (
    SELECT region, time, demand FROM sqlite_scan(?, 'Demand')
), generation AS (
    SELECT region, time,
           sum(capacity) FILTER (WHERE type = 1 AND isfinite(capacity)) AS wind_proxy,
           sum(capacity) FILTER (WHERE type = 0 AND isfinite(capacity)) AS firm_capacity,
           count(*) FILTER (WHERE type = 1) AS n_renewable,
           count(*) FILTER (WHERE type = 0) AS n_firm,
           count(*) FILTER (WHERE type = 1 AND isfinite(capacity)) AS n_renewable_capacity,
           count(*) FILTER (WHERE type = 0 AND isfinite(capacity)) AS n_firm_capacity,
           count(*) AS gen_rows,
           count(*) FILTER (WHERE type IS NULL OR type NOT IN (0, 1)) AS invalid_types
    FROM sqlite_scan(?, 'Gen')
    GROUP BY region, time
)
SELECT d.*, g.* EXCLUDE (region, time)
FROM demand d LEFT JOIN generation g USING (region, time)
"""


def _database(path):
    return str(Path(path).resolve(strict=True))


def extract(path, *, labels=False, memory_limit="2GB", threads=4):
    source = _database(path)
    with duckdb.connect(config={"memory_limit": memory_limit, "threads": threads}) as conn:
        frame = conn.execute(FEATURE_SQL, [source, source]).fetchdf()
        if labels:
            prices = conn.execute(
                "SELECT region, time, price FROM sqlite_scan(?, 'Price')", [source]
            ).fetchdf()
    for name, table in [("Demand", frame)] + ([("Price", prices)] if labels else []):
        if table.empty or table[KEYS].isna().any().any() or table.duplicated(KEYS).any():
            raise ValueError(f"{name} has empty, null, or duplicate region/time keys")
        if not table["region"].isin(REGIONS).all():
            raise ValueError(f"{name} contains unexpected regions")
    if frame["invalid_types"].fillna(0).sum():
        raise ValueError("Gen contains unsupported unit types for matched keys")
    if np.isinf(frame["demand"]).any():
        raise ValueError("Demand contains infinite values")
    times = pd.to_datetime(frame["time"], format=TIME_FORMAT)
    if (times.dt.minute.mod(5).ne(0) | times.dt.second.ne(0)).any():
        raise ValueError("expected timestamps aligned to a five-minute grid")
    frame["region_id"] = frame["region"].map({r: i for i, r in enumerate(REGIONS)})
    frame["day"] = times.dt.normalize()
    frame["slot"] = times.dt.hour * 12 + times.dt.minute // 5
    frame["weekday"] = times.dt.dayofweek
    frame["month"] = times.dt.month
    for count in ["n_renewable", "n_firm", "n_renewable_capacity", "n_firm_capacity", "gen_rows"]:
        frame[count] = frame[count].fillna(0).astype("int64")
    # A partial capacity sum remains separately observable via both counts.
    # A missing class stays missing, including when the whole snapshot is absent.
    frame["net_demand"] = frame["demand"] - frame["wind_proxy"]
    frame["net_load_ratio"] = frame["net_demand"].div(frame["firm_capacity"].where(
        frame["firm_capacity"] > 0
    ))
    by_time = frame.groupby("time", sort=False)
    frame["observed_demands"] = by_time["demand"].transform("count")
    frame["system_demand"] = by_time["demand"].transform("sum", min_count=1)
    frame["observed_net_demands"] = by_time["net_demand"].transform("count")
    frame["system_net_demand"] = by_time["net_demand"].transform("sum", min_count=1)
    if labels:
        frame = frame.merge(prices, how="left", on=KEYS, validate="one_to_one")
        if np.isinf(frame["price"]).any():
            raise ValueError("Price contains infinite values")
    return frame.sort_values(["time", "region"], ignore_index=True)


def write_features(frame, path):
    with duckdb.connect() as conn:
        conn.register("features", frame)
        conn.execute("COPY features TO ? (FORMAT PARQUET, COMPRESSION ZSTD)", [str(path)])


def read_features(path):
    with duckdb.connect() as conn:
        return conn.execute("SELECT * FROM read_parquet(?)", [str(path)]).fetchdf()
