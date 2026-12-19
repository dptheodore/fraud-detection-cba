"""Load the dataset, and then its engineered features, into Postgres. Run `alembic upgrade head` first.

python -m fraud_cba.data.load

Each step is skipped if it is already done, so on a database loaded by V1 this only adds the features.
"""

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import psycopg
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pa_csv
import pyarrow.parquet as pq
from psycopg import sql
from sqlalchemy import Engine

from fraud_cba.constants import SCENARIOS, SPLIT_FRAUDS, SPLIT_ROWS
from fraud_cba.data.download import download
from fraud_cba.db import make_engine

# column in Postgres -> column in the parquet files
COLUMNS = {
    "row_id": "row_id",
    "user_id": "user",
    "card_index": "card_index",
    "card": "card",
    "timestamp": "timestamp",
    "amount": "amount",
    "use_chip": "use_chip",
    "mcc": "mcc",
    "merchant_id": "merchant_id",
    "merchant_city": "merchant_city",
    "merchant_state": "merchant_state",
    "errors": "errors",
    "is_fraud": "is_fraud",
    "scenario_id": "scenario_id",
    "origin": "origin",
    "split": "split",
    "episode": "episode",
    "is_probe": "is_probe",
}
COPY = sql.SQL("COPY transactions ({}) FROM STDIN (FORMAT csv)").format(
    sql.SQL(", ").join(map(sql.Identifier, COLUMNS))
)


@dataclass(frozen=True)
class Expected:
    rows: dict[str, int]
    frauds: dict[str, int]


FULL_DATASET = Expected(SPLIT_ROWS, SPLIT_FRAUDS)


def _csv(batch: pa.RecordBatch) -> pa.Buffer:
    """Arrow writes CSV far faster than Python can build rows. Strings are quoted, so '' is not NULL."""
    columns = []
    for source in COLUMNS.values():
        column = batch.column(source)
        if pa.types.is_dictionary(column.type):
            column = column.cast(pa.string())
        elif source == "is_fraud":
            column = pc.equal(column, 1)  # pyright: ignore[reportAttributeAccessIssue]
        columns.append(column)
    sink = pa.BufferOutputStream()
    table = pa.table(columns, names=list(COLUMNS))
    pa_csv.write_csv(table, sink, pa_csv.WriteOptions(include_header=False, quoting_style="needed"))
    return sink.getvalue()


def _counts(cursor: psycopg.Cursor) -> Expected:
    cursor.execute(
        "SELECT split, count(*), count(*) FILTER (WHERE is_fraud) FROM transactions GROUP BY split"
    )
    found = cursor.fetchall()
    return Expected({s: n for s, n, _ in found}, {s: f for s, _, f in found})


def load_files(engine: Engine, files: Sequence[Path], expected: Expected) -> bool:
    """All or nothing, in one database transaction. False if the rows were already there."""
    raw = engine.raw_connection()
    try:
        connection = raw.driver_connection
        assert isinstance(connection, psycopg.Connection)
        with connection.transaction(), connection.cursor() as cursor:
            cursor.execute("LOCK TABLE transactions IN EXCLUSIVE MODE")
            found = _counts(cursor)
            if found == expected:
                return False
            if found.rows:
                raise RuntimeError(f"transactions already holds different data: {found}")
            cursor.executemany(
                "INSERT INTO scenarios VALUES (%s, %s) ON CONFLICT DO NOTHING", list(SCENARIOS.items())
            )
            started, done = time.time(), 0
            with cursor.copy(COPY) as copy:
                for path in files:
                    for batch in pq.ParquetFile(path).iter_batches(200_000, columns=list(COLUMNS.values())):
                        copy.write(_csv(batch).to_pybytes())
                        done += batch.num_rows
                    print(f"{done:,} rows ({time.time() - started:.0f}s)", flush=True)
            found = _counts(cursor)
            if found != expected:
                raise RuntimeError(f"loaded {found}, expected {expected}")
        connection.autocommit = True
        connection.execute("VACUUM (ANALYZE) transactions")
        connection.autocommit = False
        return True
    finally:
        raw.close()


if __name__ == "__main__":
    from fraud_cba.data.features import load_features

    engine, files = make_engine(), download()
    loaded = load_files(engine, files, FULL_DATASET)
    print("transactions loaded and verified" if loaded else "transactions already loaded")
    stored = load_features(engine, files)
    print("features stored and verified" if stored else "features already current")
