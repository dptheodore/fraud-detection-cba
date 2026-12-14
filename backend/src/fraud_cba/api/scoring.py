"""Score one transaction against its card's history in Postgres, and remember it."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

import numpy as np
import pyarrow as pa
from sqlalchemy import Connection, literal, null, select, union_all
from sqlalchemy.dialects.postgresql import insert

from fraud_cba.api.schemas import Transaction
from fraud_cba.constants import WINDOW
from fraud_cba.db import predictions, scored_transactions, transactions
from fraud_cba.features.encode import INPUT_COLUMNS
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


@dataclass(frozen=True)
class Scored:
    transaction_id: UUID
    score: float
    history_length: int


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


def card_history(
    connection: Connection, card: int, until: datetime, saved_before: datetime
) -> list[dict[str, Any]]:
    """The card's latest transactions up to `until`, oldest first.

    One more than the model's window needs, because the first step's gap is measured from the row
    before it. Scored transactions count only if they were saved before this one was, so scoring the
    same transaction again later, or with another model, sees the same history.
    """
    d, s = transactions, scored_transactions
    from_dataset = (
        select(*(d.c[c] for c in SCHEMA.names), literal(0).label("source"), d.c.row_id, null().label("saved"))
        .where(d.c.card == card, d.c.timestamp <= until)
        .order_by(d.c.timestamp.desc(), d.c.row_id.desc())
        .limit(WINDOW)
    )
    from_requests = (
        select(
            *(s.c[c] for c in SCHEMA.names),
            literal(1).label("source"),
            null().label("row_id"),
            s.c.created_at,
        )
        .where(s.c.card == card, s.c.timestamp <= until, s.c.created_at < saved_before)
        .order_by(s.c.timestamp.desc(), s.c.created_at.desc())
        .limit(WINDOW)
    )
    both = union_all(from_dataset, from_requests).subquery()
    latest = (
        select(*(both.c[c] for c in SCHEMA.names))
        .order_by(both.c.timestamp.desc(), both.c.source.desc(), both.c.row_id.desc(), both.c.saved.desc())
        .limit(WINDOW)
    )
    return [dict(row) for row in connection.execute(latest).mappings()][::-1]


def score_rows(trained: Trained, rows: list[dict[str, Any]]) -> float:
    """Score the last of `rows`, one card's transactions in time order."""
    history = CardHistory(trained.encoder.encode(pa.Table.from_pylist(rows, schema=SCHEMA)))
    return float(trained.model.score(history, np.array([len(rows) - 1]))[0])


def score_transaction(
    connection: Connection, trained: Trained, transaction: Transaction, transaction_id: UUID | None
) -> Scored:
    """Runs inside the caller's database transaction: either everything is saved or nothing is."""
    transaction_id = transaction_id or uuid4()
    values = {c: getattr(transaction, c) for c in SCHEMA.names}
    saved_at = _remember(connection, transaction_id, values)
    earlier = card_history(connection, transaction.card, transaction.timestamp, saved_at)
    score = score_rows(trained, [*earlier, values])
    connection.execute(
        insert(predictions)
        .values(
            transaction_id=transaction_id,
            model_name=trained.metadata["name"],
            model_version=trained.version,
            score=score,
        )
        .on_conflict_do_nothing()
    )
    return Scored(transaction_id, score, min(len(earlier), WINDOW - 1))
