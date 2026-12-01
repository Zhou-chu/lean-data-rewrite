"""Supply availability distribution from visible unit-capacity forecasts."""
from pathlib import Path

import duckdb
import pandas as pd

from market_price.data import KEYS

from .store import quantized_sql

FIELDS = ("concentration", "largest_share", "zero_fraction", "missing_fraction", "negative_fraction")
SUPPLY = [f"{fleet}_{name}" for fleet in ("firm", "ren") for name in FIELDS]


def write_supply(db, output):
    sqlite = str(Path(db).resolve(strict=True))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    expressions = []
    for fleet, kind in (("firm", 0), ("ren", 1)):
        stats = f"""
          max(total) FILTER (kind={kind}) AS {fleet}_total,
          max(energy) FILTER (kind={kind}) AS {fleet}_energy,
          max(peak) FILTER (kind={kind}) AS {fleet}_peak,
          max(zero_count) FILTER (kind={kind}) AS {fleet}_zero_count,
          max(observed) FILTER (kind={kind}) AS {fleet}_observed,
          max(unit_count) FILTER (kind={kind}) AS {fleet}_unit_count,
          max(negative_count) FILTER (kind={kind}) AS {fleet}_negative_count
        """
        expressions.append(stats)
    projection = []
    for fleet in ("firm", "ren"):
        pre = f"{fleet}_"
        valid = f"{pre}negative_count=0 AND {pre}total>0"
        # The integer inequality is checked under the same nonnegative hypothesis
        # as the Lean theorem. Only the final model feature uses floating point.
        projection.extend([
            f"""CASE WHEN {valid} THEN
                  CASE WHEN {pre}energy <= {pre}total * {pre}total
                       THEN {pre}energy::DOUBLE / ({pre}total * {pre}total)::DOUBLE
                       ELSE error('capacity concentration invariant violated') END
                END AS {pre}concentration""",
            f"CASE WHEN {valid} THEN {pre}peak::DOUBLE/{pre}total END AS {pre}largest_share",
            f"{pre}zero_count::DOUBLE/nullif({pre}observed,0) AS {pre}zero_fraction",
            f"1-{pre}observed::DOUBLE/nullif({pre}unit_count,0) AS {pre}missing_fraction",
            f"{pre}negative_count::DOUBLE/nullif({pre}observed,0) AS {pre}negative_fraction",
        ])
    sql = f"""
      CREATE TEMP TABLE supply_context AS
      WITH values_by_unit AS (
        SELECT region, time, type AS kind, {quantized_sql('capacity')}::HUGEINT AS amount
        FROM sqlite_scan(?, 'Gen') WHERE type IN (0,1)
      ), grouped AS (
        SELECT region,time,kind,count(*) AS unit_count, count(amount) AS observed,
               count(*) FILTER (amount=0) AS zero_count,
               count(*) FILTER (amount<0) AS negative_count,
               sum(amount) AS total, max(amount) AS peak, sum(amount*amount) AS energy
        FROM values_by_unit GROUP BY region,time,kind
      ), features AS (
        SELECT region,time,{','.join(expressions)}
        FROM grouped GROUP BY region,time
      )
      SELECT d.region,d.time,{','.join(projection)}
      FROM sqlite_scan(?, 'Demand') AS d LEFT JOIN features USING (region,time)
    """
    with duckdb.connect(config={"threads": 4, "memory_limit": "2GB"}) as conn:
        conn.execute(sql, [sqlite, sqlite])
        conn.execute("COPY supply_context TO ? (FORMAT PARQUET, COMPRESSION ZSTD)", [str(output)])


def attach_supply(frame, path):
    with duckdb.connect() as conn:
        context = conn.execute("SELECT * FROM read_parquet(?)", [str(path)]).fetchdf()
    output = pd.merge(frame, context[KEYS + SUPPLY], on=KEYS, validate="one_to_one",
                      how="left", indicator=True)
    if len(output) != len(context) or (output["_merge"] != "both").any():
        raise ValueError("supply context must match every forecast key")
    return output.drop(columns="_merge")
