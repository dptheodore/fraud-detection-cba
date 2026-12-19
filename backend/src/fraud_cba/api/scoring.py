"""Score one transaction against its card's history in Postgres, and remember it.

Each transaction's engineered features are computed once: the dataset's by the loader, into
`transaction_features`, and a scored transaction's when it is first saved, from the 30 days of
transactions saved before it. History is read with its stored features, so scoring needs no
recomputation beyond the new transaction.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal
from uuid import UUID, uuid4

import numpy as np
import numpy.typing as npt
import pyarrow as pa
from sqlalchemy import Connection, literal, null, select, union_all, update
from sqlalchemy.dialects.postgresql import insert

from fraud_cba.api.schemas import Transaction
from fraud_cba.constants import WINDOW
from fraud_cba.data.features import stored_version
from fraud_cba.db import predictions, scored_transactions, transaction_features, transactions
from fraud_cba.features.encode import INPUT_COLUMNS
from fraud_cba.features.engineered import ENGINEERED_COLUMNS, FEATURE_VERSION, LOOKBACK, from_table
from fraud_cba.features.history import CardHistory
from fraud_cba.models.registry import Trained

SCHEMA = pa.schema(
    {
        "card": pa.int64(),
        "timestamp": pa.timestamp("us"),
        "amount": pa.float64(),
        "use_chip": pa.string(),
        "mcc": pa.int32(),
        "merchant_id": pa.int64(),
        "merchant_city": pa.string(),
        "merchant_state": pa.string(),
        "errors": pa.string(),
    }
)
assert set(SCHEMA.names) == set(INPUT_COLUMNS)


class TransactionConflict(Exception):
    """The transaction id is already used by a different transaction."""


class FeaturesUnavailable(Exception):
    """Engineered features are missing, or were stored by other feature code."""


@dataclass(frozen=True)
class Scored:
    transaction_id: UUID
    score: float
    history_length: int


FeaturesStatus = Literal["current", "missing", "stale"]


def features_status(connection: Connection) -> FeaturesStatus:
    """'current', 'missing' (never loaded) or 'stale' (loaded by other feature code)."""
    version = stored_version(connection)
    return "missing" if version is None else "current" if version == FEATURE_VERSION else "stale"


def _remember(connection: Connection, transaction_id: UUID, values: dict[str, Any]) -> datetime:
    """Save the transaction unless it is already there. Returns when it was first saved."""
    t = scored_transactions
    created = connection.execute(
        insert(t)
        .values(transaction_id=transaction_id, **values)
        .on_conflict_do_nothing()
        .returning(t.c.created_at)
    ).scalar()
    if created is not None:
        return created
    saved = connection.execute(select(t).where(t.c.transaction_id == transaction_id)).one()._mapping
    if any(saved[column] != value for column, value in values.items()):
        raise TransactionConflict(transaction_id)
    return saved["created_at"]


def _known_rows(card: int, saved_before: datetime, *where: Any, limit: int | None) -> Any:
    """Dataset rows and earlier-saved scored rows of the card, newest first, with stored features."""
    d, s, f = transactions, scored_transactions, transaction_features
    from_dataset = (
        select(
            *(d.c[c] for c in SCHEMA.names),
            *(f.c[c] for c in ENGINEERED_COLUMNS),
            literal(0).label("source"),
            d.c.row_id,
            null().label("saved"),
        )
        .select_from(d.outerjoin(f, f.c.row_id == d.c.row_id))
        .where(d.c.card == card, *(w(d) for w in where))
        .order_by(d.c.timestamp.desc(), d.c.row_id.desc())
        .limit(limit)
    )
    from_requests = (
        select(
            *(s.c[c] for c in SCHEMA.names),
            *(s.c[c] for c in ENGINEERED_COLUMNS),
            literal(1).label("source"),
            null().label("row_id"),
            s.c.created_at,
        )
        .where(s.c.card == card, s.c.created_at < saved_before, *(w(s) for w in where))
        .order_by(s.c.timestamp.desc(), s.c.created_at.desc())
        .limit(limit)
    )
    both = union_all(from_dataset, from_requests).subquery()
    return (
        select(*(both.c[c] for c in (*SCHEMA.names, *ENGINEERED_COLUMNS)))
        .order_by(both.c.timestamp.desc(), both.c.source.desc(), both.c.row_id.desc(), both.c.saved.desc())
        .limit(limit)
    )


def card_history(
    connection: Connection, card: int, until: datetime, saved_before: datetime
) -> list[dict[str, Any]]:
    """The card's latest transactions up to `until`, oldest first, with their stored features.

    One more than the model's window needs, because the first step's gap is measured from the row
    before it. Scored transactions count only if they were saved before this one was, so scoring the
    same transaction again later, or with another model, sees the same history.
    """
    query = _known_rows(card, saved_before, lambda t: t.c.timestamp <= until, limit=WINDOW)
    return [dict(row) for row in connection.execute(query).mappings()][::-1]


def compute_features(
    connection: Connection, values: dict[str, Any], saved_before: datetime
) -> npt.NDArray[np.float32]:
    """The new transaction's features, from the card's transactions in its lookback window.

    Only rows strictly before its minute can count, but rows at the same minute are harmless: the
    windows leave them out by definition.
    """
    t = values["timestamp"]
    since = t - timedelta(seconds=LOOKBACK)
    query = _known_rows(
        values["card"],
        saved_before,
        lambda table: table.c.timestamp >= since,
        lambda table: table.c.timestamp < t,
        limit=None,
    )
    earlier = [{c: row[c] for c in SCHEMA.names} for row in connection.execute(query).mappings()][::-1]
    rows = pa.Table.from_pylist([*earlier, {c: values[c] for c in SCHEMA.names}], schema=SCHEMA)
    return from_table(rows)[-1]


def _ensure_features(
    connection: Connection, transaction_id: UUID, values: dict[str, Any], saved_at: datetime
) -> dict[str, float]:
    """The scored transaction's stored features, computed and stored now if this is its first time."""
    s = scored_transactions
    stored = (
        connection.execute(
            select(*(s.c[c] for c in ENGINEERED_COLUMNS)).where(s.c.transaction_id == transaction_id)
        )
        .one()
        ._mapping
    )
    if all(stored[c] is not None for c in ENGINEERED_COLUMNS):
        return dict(stored)
    computed = dict(
        zip(ENGINEERED_COLUMNS, map(float, compute_features(connection, values, saved_at)), strict=True)
    )
    connection.execute(update(s).where(s.c.transaction_id == transaction_id).values(**computed))
    return computed


def score_rows(trained: Trained, rows: list[dict[str, Any]]) -> float:
    """Score the last of `rows`, one card's transactions in time order, with features if it needs them."""
    table = pa.Table.from_pylist([{c: r[c] for c in SCHEMA.names} for r in rows], schema=SCHEMA)
    features = None
    if trained.scaler is not None:
        features = np.array([[r[c] for c in ENGINEERED_COLUMNS] for r in rows], dtype=np.float32)
        if np.isnan(features).any():
            raise FeaturesUnavailable(
                "some of this card's transactions have no stored features; run the loader"
            )
    history = CardHistory(trained.attach(trained.encoder.encode(table), features))
    return float(trained.model.score(history, np.array([len(rows) - 1]))[0])


def score_transaction(
    connection: Connection, trained: Trained, transaction: Transaction, transaction_id: UUID | None
) -> Scored:
    """Runs inside the caller's database transaction: either everything is saved or nothing is."""
    if trained.scaler is not None:
        status = features_status(connection)
        if status != "current":
            raise FeaturesUnavailable(
                "engineered features have not been loaded; run the loader"
                if status == "missing"
                else f"stored engineered features are not version {FEATURE_VERSION}; run the loader again"
            )
    transaction_id = transaction_id or uuid4()
    values = {c: getattr(transaction, c) for c in SCHEMA.names}
    saved_at = _remember(connection, transaction_id, values)
    features = _ensure_features(connection, transaction_id, values, saved_at)
    earlier = card_history(connection, transaction.card, transaction.timestamp, saved_at)
    score = score_rows(trained, [*earlier, {**values, **features}])
    connection.execute(
        insert(predictions)
        .values(
            transaction_id=transaction_id,
            model_name=trained.metadata["name"],
            feature_set=trained.feature_set,
            model_version=trained.version,
            score=score,
        )
        .on_conflict_do_nothing()
    )
    return Scored(transaction_id, score, min(len(earlier), WINDOW - 1))
