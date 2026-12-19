"""The `transaction_features` table: fill it, and check that it still matches the code.

python -m fraud_cba.data.features load      # compute from the dataset files and store; skips if current
python -m fraud_cba.data.features verify [--sample 2000] [--seed 0]

`load` runs as part of `python -m fraud_cba.data.load`. `verify` recomputes the features of a random
sample of cards from the transactions in Postgres, with the code as it is now, and fails if any stored
value differs. That catches a table filled by older feature code, or a load that went wrong.
"""

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import psycopg
import pyarrow as pa
import pyarrow.csv as pa_csv
import pyarrow.dataset as ds
from psycopg import sql
from sqlalchemy import Connection, Engine, func, select, text

from fraud_cba.data.download import download
from fraud_cba.db import feature_meta, make_engine, transaction_features, transactions
from fraud_cba.features.encode import _seconds
from fraud_cba.features.engineered import ENGINEERED_COLUMNS, FEATURE_VERSION, compute_in_chunks

COPY = sql.SQL("COPY transaction_features ({}) FROM STDIN (FORMAT csv)").format(
    sql.SQL(", ").join(map(sql.Identifier, ["row_id", *ENGINEERED_COLUMNS]))
)
BATCH = 200_000
RTOL, ATOL = 1e-5, 1e-4  # float32 storage; sums are rolled, so the last digits depend on the start


def stored_version(connection: Connection) -> str | None:
    """The FEATURE_VERSION the table was filled with, or None if it has not been filled."""
    return connection.execute(select(feature_meta.c.feature_version)).scalar_one_or_none()


def features_from_files(files: Sequence[Path]) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]:
    table = ds.dataset(list(files), format="parquet").to_table(
        columns=["row_id", "card", "timestamp", "amount"]
    )
    row_id = table["row_id"].to_numpy().astype(np.int64)
    features = compute_in_chunks(
        table["card"].to_numpy().astype(np.int64),
        _seconds(table),
        table["amount"].to_numpy().astype(np.float64),
    )
    return row_id, features


def load_features(engine: Engine, files: Sequence[Path]) -> bool:
    """All or nothing, in one database transaction. False if the table is already current.

    A table filled by another FEATURE_VERSION is emptied and filled again: it is derived data.
    """
    with engine.connect() as connection:
        rows = connection.execute(select(func.count()).select_from(transactions)).scalar_one()
        meta = connection.execute(select(feature_meta)).mappings().one_or_none()
    if rows == 0:
        raise RuntimeError("load the transactions first")
    if meta is not None and meta["feature_version"] == FEATURE_VERSION and meta["rows"] == rows:
        return False
    started = time.time()
    row_id, features = features_from_files(files)
    if len(row_id) != rows:
        raise RuntimeError(f"the files hold {len(row_id):,} rows, transactions {rows:,}")
    print(f"computed {len(row_id):,} rows of features ({time.time() - started:.0f}s)", flush=True)
    raw = engine.raw_connection()
    try:
        connection = raw.driver_connection
        assert isinstance(connection, psycopg.Connection)
        with connection.transaction(), connection.cursor() as cursor:
            cursor.execute("LOCK TABLE transaction_features, feature_meta IN EXCLUSIVE MODE")
            cursor.execute("TRUNCATE transaction_features, feature_meta")
            options = pa_csv.WriteOptions(include_header=False)
            with cursor.copy(COPY) as copy:
                for i in range(0, len(row_id), BATCH):
                    part = pa.table(
                        [pa.array(row_id[i : i + BATCH])]
                        + [pa.array(features[i : i + BATCH, j]) for j in range(len(ENGINEERED_COLUMNS))],
                        names=["row_id", *ENGINEERED_COLUMNS],
                    )
                    sink = pa.BufferOutputStream()
                    pa_csv.write_csv(part, sink, options)
                    copy.write(sink.getvalue().to_pybytes())
            cursor.execute("SELECT count(*) FROM transaction_features")
            stored = cursor.fetchone()
            if stored is None or stored[0] != rows:
                raise RuntimeError(f"stored {stored} rows of features, expected {rows}")
            cursor.execute(
                "INSERT INTO feature_meta (id, feature_version, rows) VALUES (1, %s, %s)",
                (FEATURE_VERSION, rows),
            )
        connection.autocommit = True
        connection.execute("VACUUM (ANALYZE) transaction_features")
        connection.autocommit = False
        print(f"stored ({time.time() - started:.0f}s)", flush=True)
        return True
    finally:
        raw.close()


def verify(engine: Engine, sample: int = 2000, seed: int = 0) -> list[str]:
    """Problems found in the stored features of `sample` random cards; empty if there are none."""
    problems: list[str] = []
    with engine.connect() as connection:
        version = stored_version(connection)
        if version is None:
            return ["transaction_features has not been filled"]
        if version != FEATURE_VERSION:
            problems.append(
                f"transaction_features holds features {version}, the code computes {FEATURE_VERSION}"
            )
        cards = np.asarray(connection.execute(select(transactions.c.card).distinct()).scalars().all())
        pick = np.random.default_rng(seed).choice(cards, min(sample, len(cards)), replace=False)
        missing = connection.execute(
            text(
                "SELECT count(*) FROM transactions t LEFT JOIN transaction_features f USING (row_id) "
                "WHERE f.row_id IS NULL"
            )
        ).scalar_one()
        if missing:
            problems.append(f"{missing:,} transactions have no stored features")
        query = (
            select(
                transactions.c.row_id,
                transactions.c.card,
                transactions.c.timestamp,
                transactions.c.amount,
                *(transaction_features.c[name] for name in ENGINEERED_COLUMNS),
            )
            .join(transaction_features, transaction_features.c.row_id == transactions.c.row_id)
            .where(transactions.c.card.in_([int(c) for c in pick]))
            .order_by(transactions.c.card, transactions.c.timestamp, transactions.c.row_id)
        )
        rows = connection.execute(query).all()
    if not rows:
        return [*problems, "no stored features found for the sampled cards"]
    table = pa.Table.from_pylist([r._asdict() for r in rows])
    stored = np.column_stack([table[name].to_numpy() for name in ENGINEERED_COLUMNS]).astype(np.float32)
    fresh = compute_in_chunks(
        table["card"].to_numpy().astype(np.int64),
        _seconds(table),
        table["amount"].to_numpy().astype(np.float64),
    )
    bad = ~np.isclose(stored, fresh, rtol=RTOL, atol=ATOL)
    for j in np.flatnonzero(bad.any(axis=0)):
        i = int(np.flatnonzero(bad[:, j])[0])
        problems.append(
            f"{ENGINEERED_COLUMNS[j]}: {int(bad[:, j].sum()):,} of {len(rows):,} rows differ, e.g. row_id "
            f"{table['row_id'][i]} stored {stored[i, j]!r}, computed {fresh[i, j]!r}"
        )
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("load")
    check = commands.add_parser("verify")
    check.add_argument("--sample", type=int, default=2000, help="cards to recompute")
    check.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    engine = make_engine()
    if args.command == "load":
        print(
            "features stored and verified"
            if load_features(engine, download())
            else "features already current"
        )
        return 0
    problems = verify(engine, args.sample, args.seed)
    for problem in problems:
        print(f"FAIL: {problem}")
    if not problems:
        print(f"ok: stored features match the code ({FEATURE_VERSION}) on {args.sample} cards")
    return int(bool(problems))


if __name__ == "__main__":
    sys.exit(main())
