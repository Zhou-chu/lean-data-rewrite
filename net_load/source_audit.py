"""Compare an exact context with an independent static SQLite implementation."""
import argparse
from contextlib import closing
from itertools import zip_longest
import json
from pathlib import Path
import sqlite3
from time import perf_counter

import duckdb

from rewrite_lab.certify import write_json


REFERENCE = """
    WITH renewable AS (
        SELECT region,time,sum(CAST(round(capacity*1000000,0) AS INTEGER)) AS renewable,
               count(capacity) AS observed,count(*) AS unit_rows
        FROM Gen WHERE type=1 GROUP BY region,time
    ), demand_amount AS (
        SELECT region,time,CAST(round(demand*1000000,0) AS INTEGER) AS amount FROM Demand
    )
    SELECT d.region,d.time,r.renewable,coalesce(r.observed,0),d.amount-r.renewable,
           d.amount,coalesce(r.unit_rows,0)
    FROM demand_amount d LEFT JOIN renewable r USING(region,time)
    ORDER BY d.region,d.time
"""


def compare(input_db, context):
    started = perf_counter()
    source = Path(input_db).resolve(strict=True)
    expected_context = str(Path(context).resolve(strict=True))
    marker = object()
    count = differences = 0
    with (closing(sqlite3.connect(source.as_uri()+"?mode=ro", uri=True)) as reference,
          duckdb.connect() as comparison):
        original = reference.execute(REFERENCE)
        exported = comparison.execute("""
            SELECT region,time,renewable_micro_mw,renewable_observed,net_micro_mw,
                   demand_micro_mw,renewable_unit_rows
            FROM read_parquet(?) ORDER BY region,time
        """, [expected_context])
        while True:
            original_rows, exported_rows = original.fetchmany(16384), exported.fetchmany(16384)
            if not original_rows and not exported_rows:
                break
            for wanted, actual in zip_longest(original_rows, exported_rows, fillvalue=marker):
                count += 1
                differences += int(wanted != actual)
    if count == 0:
        raise ValueError("source comparison contains no demand keys")
    return {"comparison_keys": count, "differing_rows": differences,
            "independent_reference": "SQLite GROUP BY + read-only source",
            "observed_seconds": perf_counter()-started}


def main():
    parser = argparse.ArgumentParser(prog="python -m net_load.source_audit")
    parser.add_argument("input_db", type=Path)
    parser.add_argument("context", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.input_db, args.context)
    write_json(args.out, report)
    print(json.dumps(report))
    return int(report["differing_rows"] != 0)


if __name__ == "__main__":
    raise SystemExit(main())
