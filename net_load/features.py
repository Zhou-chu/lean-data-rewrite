"""Inference-time net-load context with exact timestamp matching and no label reads."""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from market_price.data import FEATURES, KEYS, TIME_FORMAT

from .store import quantized_sql

RENEWABLE = "renewable_micro_mw"
NET = "net_micro_mw"
OBSERVED = "renewable_observed"
CONTEXT_COLUMNS = [RENEWABLE, OBSERVED, NET]

EXTRA = ["net_exact", "renewable_coverage", "system_net_exact", "net_share",
         "physical_scarcity", "system_scarcity", "net_vs_region_median"]
for minutes in (5, 30, 60):
    EXTRA.extend([f"net_ramp_{minutes}", f"system_ramp_{minutes}", f"scarcity_ramp_{minutes}"])
DAY_EXTRA = ["net_day_anomaly", "net_day_span", "net_day_position",
             "system_day_anomaly", "scarcity_day_peak_distance", "day_has_all_intervals"]
CONTEXT_FEATURES = FEATURES + EXTRA
DAY_FEATURES = CONTEXT_FEATURES + DAY_EXTRA


def write_context(db, output):
    source = str(Path(db).resolve(strict=True))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    cap = quantized_sql("capacity")
    demand = quantized_sql("demand")
    with duckdb.connect(config={"threads": 4, "memory_limit": "2GB"}) as conn:
        conn.execute(f"""
          CREATE TEMP TABLE net_context AS
            WITH unit_amount AS (
              SELECT region, time, {cap} AS u
              FROM sqlite_scan(?, 'Gen') WHERE type=1
            ), grp AS (
              SELECT region, time, sum(u)::DECIMAL(38,0) AS {RENEWABLE},
                     count(u)::BIGINT AS {OBSERVED}
              FROM unit_amount GROUP BY region, time
            )
            SELECT d.region, d.time, g.{RENEWABLE}, coalesce(g.{OBSERVED}, 0) AS {OBSERVED},
                   ({demand}::HUGEINT - g.{RENEWABLE}::HUGEINT)::DECIMAL(38,0) AS {NET}
            FROM sqlite_scan(?, 'Demand') d LEFT JOIN grp g USING (region, time)
        """, [source, source])
        conn.execute("COPY net_context TO ? (FORMAT PARQUET, COMPRESSION ZSTD)", [str(output)])


def read_context(path):
    with duckdb.connect() as conn:
        return conn.execute("SELECT * FROM read_parquet(?)", [str(path)]).fetchdf()


def augment(frame, context):
    out = frame.merge(context[KEYS + CONTEXT_COLUMNS], on=KEYS, how="left",
                      validate="one_to_one", indicator=True)
    if not out["_merge"].eq("both").all() or len(context) != len(out):
        raise ValueError("context must match all inference keys exactly once")
    out = out.drop(columns="_merge")
    out["net_exact"] = out[NET].astype(float) / 1_000_000
    out["renewable_coverage"] = out[OBSERVED].div(out["n_renewable"].where(out["n_renewable"] > 0))
    systems = out.groupby("time", sort=False)
    out["system_net_exact"] = systems["net_exact"].transform("sum", min_count=1)
    out["net_share"] = out["net_exact"].div(out["system_net_exact"].replace(0, np.nan))
    out["physical_scarcity"] = out["net_exact"].div(out["firm_capacity"].where(out["firm_capacity"] > 0))
    capacity = systems["firm_capacity"].transform("sum", min_count=1)
    out["system_scarcity"] = out["system_net_exact"].div(capacity.where(capacity > 0))
    out["net_vs_region_median"] = out["physical_scarcity"] - systems["physical_scarcity"].transform("median")
    stamps = pd.to_datetime(out["time"], format=TIME_FORMAT)
    reg = out["region"]
    exact = out[["net_exact", "system_net_exact", "physical_scarcity"]].set_axis(
        pd.MultiIndex.from_arrays([reg, stamps])
    )
    for minutes in (5, 30, 60):
        want = stamps - pd.Timedelta(minutes=minutes)
        elapsed = exact.reindex(pd.MultiIndex.from_arrays([reg, want])).reset_index(drop=True)
        eligible = stamps.dt.normalize().eq(want.dt.normalize())
        for target, origin in (("net", "net_exact"), ("system", "system_net_exact"),
                               ("scarcity", "physical_scarcity")):
            out[f"{target}_ramp_{minutes}"] = (out[origin] - elapsed[origin]).where(eligible)
    by_day = out.groupby(["region", "day"], sort=False)
    out["net_day_anomaly"] = out["net_exact"] - by_day["net_exact"].transform("mean")
    low = by_day["net_exact"].transform("min")
    out["net_day_span"] = by_day["net_exact"].transform("max") - low
    out["net_day_position"] = (out["net_exact"] - low).div(out["net_day_span"].replace(0, np.nan))
    out["system_day_anomaly"] = out["system_net_exact"] - by_day["system_net_exact"].transform("mean")
    out["scarcity_day_peak_distance"] = by_day["physical_scarcity"].transform("max") - out["physical_scarcity"]
    full_day = by_day["slot"].transform("nunique").eq(288)
    out["day_has_all_intervals"] = full_day.astype("int8")
    out.loc[~full_day, DAY_EXTRA[:-1]] = np.nan
    return out
