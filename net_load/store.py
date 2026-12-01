"""DuckDB implementation of versioned, exact renewable snapshots and net load."""
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pandas as pd

from market_price.blend import REGIONS
from rewrite_lab.certify import check_receipt

from .expressions import MISSING
from .rule import NetLoadFamily

# 100,000,000 MW after quantization. BIGINT observations and a HUGEINT sum leave
# room for every per-batch affine intermediate under the supported row-count bound.
MAX_MICRO_MW = 10**14
KEYS = "region, stamp, unit"
GROUP = "region, stamp"
STATS_SCHEMA = """
CREATE TABLE IF NOT EXISTS renewable_stats(
  region VARCHAR, stamp TIMESTAMP, total HUGEINT NOT NULL, observed HUGEINT NOT NULL,
  unit_rows HUGEINT NOT NULL CHECK (unit_rows > 0 AND observed BETWEEN 0 AND unit_rows),
  PRIMARY KEY(region, stamp)
);
"""
SCHEMA = f"""
CREATE TABLE IF NOT EXISTS state_version(singleton BOOLEAN PRIMARY KEY CHECK (singleton), version BIGINT NOT NULL);
INSERT INTO state_version VALUES (true, 0) ON CONFLICT DO NOTHING;
CREATE TABLE IF NOT EXISTS batch_log(id VARCHAR PRIMARY KEY, digest VARCHAR NOT NULL, version BIGINT NOT NULL);
CREATE TABLE IF NOT EXISTS demand(
  region VARCHAR, stamp TIMESTAMP, amount BIGINT CHECK (abs(amount::HUGEINT) <= {MAX_MICRO_MW}),
  PRIMARY KEY(region, stamp)
);
CREATE TABLE IF NOT EXISTS observations(
  region VARCHAR, stamp TIMESTAMP, unit VARCHAR,
  amount BIGINT CHECK (abs(amount::HUGEINT) <= {MAX_MICRO_MW}),
  PRIMARY KEY(region, stamp, unit)
);
{STATS_SCHEMA}
"""

FULL = """
SELECT region, stamp, COALESCE(sum(amount), 0)::HUGEINT AS total,
       count(amount)::HUGEINT AS observed, count(*)::HUGEINT AS unit_rows
FROM observations
GROUP BY region, stamp
"""


def quantized_sql(column):
    # Call sites supply fixed column names. NULL is retained.
    return (f"CASE WHEN {column} IS NULL THEN NULL WHEN NOT isfinite({column}) "
            f"OR abs({column} * 1000000) > {MAX_MICRO_MW} THEN error('micro-MW out of range') "
            f"ELSE round({column} * 1000000)::BIGINT END")


@dataclass(frozen=True)
class Snapshot:
    """A present unit row. None inside the snapshot represents SQL NULL."""
    amount: int | None


@dataclass(frozen=True)
class Change:
    region: str
    stamp: datetime
    unit: str
    before: Snapshot | None
    after: Snapshot | None


@dataclass(frozen=True)
class DemandChange:
    """Change a nullable demand value while preserving its key."""
    region: str
    stamp: datetime
    before: int | None
    after: int | None


@dataclass(frozen=True)
class Application:
    version: int
    replayed: bool


def _validate_key(region, stamp):
    if region not in REGIONS:
        raise ValueError("unexpected region")
    if (not isinstance(stamp, datetime) or stamp.tzinfo is not None or not 1900 <= stamp.year <= 2200
            or stamp.minute % 5
            or stamp.second or stamp.microsecond):
        raise ValueError("expected a naive timestamp on the five-minute grid in years 1900–2200")


def _validate_amount(amount):
    if amount is not None and (type(amount) is not int or abs(amount) > MAX_MICRO_MW):
        raise ValueError("expected bounded integer micro-MW or NULL")


def patch_frame(changes):
    rows = []
    identity = []
    seen = set()
    for patch in changes:
        r, t, u, before, after = patch.region, patch.stamp, patch.unit, patch.before, patch.after
        _validate_key(r, t)
        if not isinstance(u, str) or not 0 < len(u) <= 128:
            raise ValueError("unit must be a nonempty short string")
        key = (r, t, u)
        if key in seen:
            raise ValueError("duplicate key in batch")
        seen.add(key)
        if before is None and after is None:
            raise ValueError("a change needs a before or after row")
        old = before.amount if before is not None else None
        new = after.amount if after is not None else None
        _validate_amount(old)
        _validate_amount(new)
        rows.append((r, t, u, before is not None, old, after is not None, new))
        identity.append((r, t.isoformat(), u, before is not None, old, after is not None, new))
    df = pd.DataFrame({
        "region": pd.array([x[0] for x in rows], dtype="string"),
        "stamp": pd.to_datetime([x[1] for x in rows]),
        "unit": pd.array([x[2] for x in rows], dtype="string"),
        "had_before": pd.array([x[3] for x in rows], dtype="bool"),
        "old_amount": pd.array([x[4] for x in rows], dtype="Int64"),
        "has_after": pd.array([x[5] for x in rows], dtype="bool"),
        "new_amount": pd.array([x[6] for x in rows], dtype="Int64"),
    })
    return df, sorted(identity, key=lambda row: row[:3])


def demand_patch_frame(changes):
    rows = []
    keys = set()
    for row in changes:
        r, t, before, after = row.region, row.stamp, row.before, row.after
        _validate_key(r, t)
        _validate_amount(before)
        _validate_amount(after)
        key = (r, t)
        if key in keys:
            raise ValueError("duplicate demand key in batch")
        keys.add(key)
        rows.append((r, t, before, after))
    if not rows:
        return None, []
    frame = pd.DataFrame({
        "region": pd.array([x[0] for x in rows], dtype="string"),
        "stamp": pd.to_datetime([x[1] for x in rows]),
        "before": pd.array([x[2] for x in rows], dtype="Int64"),
        "after": pd.array([x[3] for x in rows], dtype="Int64"),
    })
    canonical = sorted((r, t.isoformat(), before, after) for r, t, before, after in rows)
    return frame, canonical


class NetLoadStore:
    def __init__(self, path=":memory:", *, receipt=None, threads=4, _adapter_candidate=None):
        if type(threads) is not int or threads < 1:
            raise ValueError("threads must be positive")
        self.candidate = _adapter_candidate
        self.reason = "no proof receipt requested"
        if receipt is not None:
            family = NetLoadFamily()
            try:
                item = check_receipt(receipt, family)
            except (OSError, ValueError, TypeError, AttributeError) as exc:
                self.reason = str(exc)
            else:
                self.candidate = family.parse(item["candidate"])
                self.reason = None
        self.route = "incremental" if self.candidate is not None else "full"
        self.conn = duckdb.connect(str(path), config={"threads": threads})
        try:
            with self._transaction():
                self.conn.execute(SCHEMA)
                columns = self.conn.execute("SELECT name FROM pragma_table_info('renewable_stats')").fetchall()
                if ("unit_rows",) not in columns:
                    # Only this derived table changed. Preserve input rows and all commit IDs.
                    self.conn.execute("DROP TABLE renewable_stats")
                    self.conn.execute(STATS_SCHEMA)
                    self.conn.execute("INSERT INTO renewable_stats " + FULL)
        except BaseException:
            self.conn.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.conn.close()

    @property
    def version(self):
        return self.conn.execute("SELECT version FROM state_version").fetchone()[0]

    def set_demand(self, rows):
        clean = list(rows)
        for r, t, value in clean:
            _validate_key(r, t)
            _validate_amount(value)
        frame = pd.DataFrame({
            "region": pd.array([x[0] for x in clean], dtype="string"),
            "stamp": pd.to_datetime([x[1] for x in clean]),
            "amount": pd.array([x[2] for x in clean], dtype="Int64"),
        })
        self.conn.register("demand_input", frame)
        try:
            with self._transaction():
                self._empty_store()
                self.conn.execute("INSERT INTO demand SELECT * FROM demand_input")
        finally:
            self.conn.unregister("demand_input")

    def _empty_store(self):
        if self.version or self.conn.execute("SELECT EXISTS(SELECT 1 FROM demand)").fetchone()[0]:
            raise ValueError("demand is fixed once the store is initialized")

    @contextmanager
    def _transaction(self):
        self.conn.execute("BEGIN")
        try:
            yield
            self.conn.execute("COMMIT")
        except BaseException:
            try:
                self.conn.execute("ROLLBACK")
            except duckdb.TransactionException:
                pass
            raise

    def _delta_sql(self):
        def expr(expression, col, prior, after):
            return expression.render({"state": f"coalesce(s.{col}, 0::HUGEINT)",
                                      "old": f"p.{prior}", "new": f"p.{after}"}, hugeint_literals=True)
        amount = expr(self.candidate.amount, "total", "old_total", "new_total")
        count = expr(self.candidate.coverage, "observed", "old_count", "new_count")
        units = expr(self.candidate.coverage, "unit_rows", "old_rows", "new_rows")
        return f"""
        WITH p AS (
          SELECT region, stamp,
                 coalesce(sum(old_amount), 0)::HUGEINT AS old_total,
                 coalesce(sum(new_amount), 0)::HUGEINT AS new_total,
                 count(old_amount)::HUGEINT AS old_count,
                 count(new_amount)::HUGEINT AS new_count,
                 count(*) FILTER (WHERE had_before)::HUGEINT AS old_rows,
                 count(*) FILTER (WHERE has_after)::HUGEINT AS new_rows
          FROM patch GROUP BY region, stamp
        )
        SELECT p.region, p.stamp, {amount} AS total, {count} AS observed, {units} AS unit_rows
        FROM p LEFT JOIN renewable_stats AS s USING(region, stamp)
        """

    def _refresh(self, route):
        if route == "incremental":
            source, cleanup = self._delta_sql(), ""
        elif route == "scoped":
            # Same full reference grouped only over keys touched by the patch.
            source = """
              SELECT p.region, p.stamp, coalesce(sum(o.amount), 0)::HUGEINT AS total,
                     count(o.amount)::HUGEINT AS observed, count(o.unit)::HUGEINT AS unit_rows
              FROM (SELECT DISTINCT region, stamp FROM patch) AS p
              LEFT JOIN observations AS o USING(region, stamp)
              GROUP BY p.region, p.stamp
            """
            cleanup = ""
        else:
            source, cleanup = FULL, "WHEN NOT MATCHED BY SOURCE THEN DELETE"
        self.conn.execute(f"""
          MERGE INTO renewable_stats AS s USING ({source}) AS n USING (region, stamp)
          WHEN MATCHED AND n.unit_rows = 0 THEN DELETE
          WHEN MATCHED THEN UPDATE SET total = n.total, observed = n.observed, unit_rows = n.unit_rows
          WHEN NOT MATCHED AND n.unit_rows > 0 THEN INSERT (region, stamp, total, observed, unit_rows)
            VALUES (n.region, n.stamp, n.total, n.observed, n.unit_rows)
          {cleanup}
        """)

    def apply(self, batch_id, expected_version, changes, *, demand_changes=()):
        return self._apply(batch_id, expected_version, changes, self.route, demand_changes)

    def _apply(self, batch_id, expected_version, changes, route, demand_changes=()):
        if not isinstance(batch_id, str) or not 0 < len(batch_id) <= 128:
            raise ValueError("batch id must be a nonempty short string")
        if type(expected_version) is not int or expected_version < 0:
            raise ValueError("expected version must be a nonnegative integer")
        df, canonical = patch_frame(changes)
        demand_frame, demand_id = demand_patch_frame(demand_changes)
        identity = [expected_version, canonical]
        if demand_id:
            identity.append(demand_id)
        digest = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        self.conn.register("patch", df)
        try:
            if demand_frame is not None:
                self.conn.register("demand_patch", demand_frame)
            with self._transaction():
                prior = self.conn.execute("SELECT digest, version FROM batch_log WHERE id = ?",
                                          [batch_id]).fetchone()
                if prior:
                    if prior[0] != digest:
                        raise ValueError("batch id reused with a different payload")
                    return Application(prior[1], True)
                if self.version != expected_version:
                    raise ValueError("stale version")
                if demand_frame is not None:
                    self._apply_demand_patch()
                if self.conn.execute("""
                    SELECT 1 FROM patch p LEFT JOIN demand d USING(region, stamp)
                    LEFT JOIN observations o USING(region, stamp, unit)
                    WHERE d.region IS NULL OR p.had_before <> (o.unit IS NOT NULL)
                       OR (p.had_before AND p.old_amount IS DISTINCT FROM o.amount)
                    LIMIT 1
                """).fetchone():
                    raise ValueError("before image or demand key differs from stored snapshot")
                self.conn.execute("""
                    DELETE FROM observations AS o USING patch AS p
                    WHERE o.region=p.region AND o.stamp=p.stamp AND o.unit=p.unit AND NOT p.has_after
                """)
                self.conn.execute("""
                    UPDATE observations AS o SET amount = p.new_amount FROM patch AS p
                    WHERE o.region=p.region AND o.stamp=p.stamp AND o.unit=p.unit
                      AND p.had_before AND p.has_after
                """)
                self.conn.execute("""
                    INSERT INTO observations
                    SELECT region, stamp, unit, new_amount FROM patch WHERE NOT had_before AND has_after
                """)
                if canonical:
                    self._refresh(route)
                version = expected_version + 1
                self.conn.execute("UPDATE state_version SET version = ?", [version])
                self.conn.execute("INSERT INTO batch_log VALUES (?, ?, ?)", [batch_id, digest, version])
                return Application(version, False)
        finally:
            self.conn.unregister("patch")
            if demand_frame is not None:
                self.conn.unregister("demand_patch")

    def _apply_demand_patch(self):
        if self.conn.execute("""
            SELECT 1 FROM demand_patch p LEFT JOIN demand d USING(region, stamp)
            WHERE d.region IS NULL OR p.before IS DISTINCT FROM d.amount LIMIT 1
        """).fetchone():
            raise ValueError("demand before image differs from stored snapshot")
        self.conn.execute("""
            UPDATE demand AS d SET amount = p.after
            FROM demand_patch p WHERE d.region=p.region AND d.stamp=p.stamp
        """)

    def _read_sql(self, reference=False, *, state_values=False):
        # SQL evaluates the accepted predicate against integral state, including the absent group.
        use_summary = self.route == "incremental" and not reference
        predicate = MISSING[self.candidate.missing][1] if use_summary else "observed = 0"
        source = "renewable_stats" if use_summary else f"({FULL})"
        state = ", demand, unit_rows" if state_values else ""
        return f"""
            WITH v AS (
                SELECT d.region, d.stamp, d.amount AS demand,
                       coalesce(s.total, 0::HUGEINT) AS total,
                       coalesce(s.observed, 0::HUGEINT) AS observed,
                       coalesce(s.unit_rows, 0::HUGEINT) AS unit_rows
                FROM demand AS d LEFT JOIN {source} AS s USING (region, stamp)
            )
            SELECT region, stamp, CASE WHEN {predicate} THEN NULL ELSE total END AS total,
                   observed, CASE WHEN {predicate} THEN NULL ELSE demand::HUGEINT - total END AS net {state}
            FROM v ORDER BY stamp, region
        """

    def read(self, *, reference=False, state_values=False):
        return self.conn.execute(self._read_sql(reference, state_values=state_values)).fetchall()

    def export_context(self, path, *, state_values=False, expected_version=None):
        """Atomically publish the feature context of one committed version."""
        if expected_version is not None and (type(expected_version) is not int or expected_version < 0):
            raise ValueError("expected version must be a nonnegative integer")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        extra_fields = ""
        if state_values:
            extra_fields = """,
                s.demand::DECIMAL(38,0) AS demand_micro_mw,
                s.unit_rows::BIGINT AS renewable_unit_rows
            """
        with TemporaryDirectory(prefix=".net-context-", dir=path.parent) as scratch:
            pending = Path(scratch) / "snapshot.parquet"
            with self._transaction():
                version = self.version
                if expected_version is not None and version != expected_version:
                    raise ValueError("stale version for feature export")
                self.conn.execute(f"""
                    COPY (
                        SELECT s.region, strftime(s.stamp, '%Y/%m/%d %H:%M:%S') AS time,
                               s.total::DECIMAL(38,0) AS renewable_micro_mw,
                               s.observed::BIGINT AS renewable_observed,
                               s.net::DECIMAL(38,0) AS net_micro_mw {extra_fields}
                        FROM ({self._read_sql(state_values=state_values)}) AS s
                    ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
                """, [str(pending)])
            pending.replace(path)
        return version

    def seed_from_sqlite(self, db, start, end, *, observations_before=None):
        _validate_key(REGIONS[0], start)
        _validate_key(REGIONS[0], end)
        if not start < end:
            raise ValueError("seed start must precede end")
        upper = end if observations_before is None else observations_before
        _validate_key(REGIONS[0], upper)
        if not start <= upper <= end:
            raise ValueError("observation cutoff must be inside the demand window")
        source = str(Path(db).resolve(strict=True))
        args = [source, start.strftime("%Y/%m/%d %H:%M:%S"), end.strftime("%Y/%m/%d %H:%M:%S")]
        with self._transaction():
            self._empty_store()
            self.conn.execute(f"""
              INSERT INTO demand
              SELECT region, strptime(time,'%Y/%m/%d %H:%M:%S'), {quantized_sql('demand')}
              FROM sqlite_scan(?, 'Demand') WHERE time>=? AND time<?
            """, args)
            self.conn.execute(f"""
              INSERT INTO observations
              SELECT g.region, d.stamp, g.duid, {quantized_sql('g.capacity')}
              FROM sqlite_scan(?, 'Gen') AS g
              JOIN demand d ON (g.region=d.region AND g.time=strftime(d.stamp,'%Y/%m/%d %H:%M:%S'))
              WHERE g.time>=? AND g.time<? AND g.type=1
            """, [*args[:2], upper.strftime("%Y/%m/%d %H:%M:%S")])
            if not self.conn.execute("SELECT EXISTS(SELECT 1 FROM demand)").fetchone()[0]:
                raise ValueError("no demand in seed interval")
            if self.conn.execute("""
              SELECT 1 FROM demand WHERE region NOT IN ('R1','R2','R3','R4','R5')
                OR date_part('minute',stamp)%5<>0 OR date_part('second',stamp)<>0 LIMIT 1
            """).fetchone():
                raise ValueError("invalid key in seed interval")
            self.conn.execute("INSERT INTO renewable_stats " + FULL)

    def append_from_sqlite(self, db, start, end, batch, expected_version):
        """Append one raw forecast slice onto a previously initialized demand spine."""
        _validate_key(REGIONS[0], start)
        _validate_key(REGIONS[0], end)
        if not start < end:
            raise ValueError("append start must precede end")
        source = str(Path(db).resolve(strict=True))
        rows = self.conn.execute(f"""
           SELECT region, strptime(time,'%Y/%m/%d %H:%M:%S'), duid, {quantized_sql('capacity')}
           FROM sqlite_scan(?, 'Gen') WHERE time>=? AND time<? AND type=1
        """, [source, start.strftime("%Y/%m/%d %H:%M:%S"), end.strftime("%Y/%m/%d %H:%M:%S")]).fetchall()
        if not rows:
            raise ValueError("no renewable observations in append interval")
        return self.apply(batch, expected_version,
                          (Change(r, stamp, unit, None, Snapshot(amount)) for r, stamp, unit, amount in rows))


def replay_adapter(candidate):
    stamp = datetime(1997, 1, 1)
    empty = datetime(1997, 1, 1, 0, 5)
    s = Snapshot
    changes = [
        [Change("R1", stamp, "a", None, s(0)), Change("R1", stamp, "b", None, s(None)),
         Change("R2", stamp, "z", None, s(2))],
        [Change("R1", stamp, "a", s(0), s(-9)), Change("R1", stamp, "b", s(None), s(9)),
         Change("R2", stamp, "z", s(2), s(None))],
        [Change("R1", stamp, "a", s(-9), None), Change("R1", stamp, "b", s(9), None)],
        [],
    ]
    demand_changes = [
        [],
        [DemandChange("R1", stamp, 10, 15)],
        [DemandChange("R1", stamp, 15, None)],
        [DemandChange("R1", stamp, None, 0)],
    ]
    with NetLoadStore(threads=1, _adapter_candidate=candidate) as store:
        store.set_demand([("R1", stamp, 10), ("R1", empty, 10), ("R2", stamp, None)])
        for i, (rows, demands) in enumerate(zip(changes, demand_changes)):
            store.apply(str(i), i, rows, demand_changes=demands)
            if store.read(state_values=True) != store.read(reference=True, state_values=True):
                raise ValueError(f"DuckDB adapter differs from recomputation at batch {i}")
    return len(changes) * 3
