"""Tables and connections. Alembic's migrations are what actually creates the tables."""

from sqlalchemy import (
    URL,
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Double,
    Engine,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    SmallInteger,
    Table,
    Text,
    Uuid,
    create_engine,
    func,
)

from fraud_cba.config import settings

metadata = MetaData(
    naming_convention={
        "pk": "pk_%(table_name)s",
        "fk": "fk_%(table_name)s_%(column_0_name)s",
        "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    }
)


def _transaction_columns() -> list[Column]:
    """What a transaction is, whether it came from the dataset or from /predict."""
    return [
        Column("card", BigInteger, nullable=False),
        Column("timestamp", DateTime(timezone=False), nullable=False),  # local time, as in the dataset
        Column("amount", Double, nullable=False),
        Column("use_chip", Text, nullable=False),
        Column("mcc", Integer, nullable=False),
        Column("merchant_id", BigInteger, nullable=False),
        Column("merchant_city", Text, nullable=False),
        Column("merchant_state", Text, nullable=False),
        Column("errors", Text, nullable=False),
    ]


scenarios = Table(
    "scenarios",
    metadata,
    Column("scenario_id", SmallInteger, primary_key=True, autoincrement=False),
    Column("name", Text, nullable=False),
)

transactions = Table(
    "transactions",
    metadata,
    Column("row_id", BigInteger, primary_key=True, autoincrement=False),
    Column("user_id", Integer, nullable=False),
    Column("card_index", SmallInteger, nullable=False),
    *_transaction_columns(),
    Column("is_fraud", Boolean, nullable=False),
    Column("scenario_id", SmallInteger, ForeignKey("scenarios.scenario_id"), nullable=False),
    Column("origin", Text, nullable=False),
    Column("split", Text, nullable=False),
    Column("episode", Integer, nullable=False),
    Column("is_probe", Boolean, nullable=False),
    # Timestamps are to the minute, so row_id decides the order within one.
    Index(None, "card", "timestamp", "row_id"),
)

scored_transactions = Table(
    "scored_transactions",
    metadata,
    Column("transaction_id", Uuid, primary_key=True),
    *_transaction_columns(),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.clock_timestamp()),
    Index(None, "card", "timestamp"),
)

predictions = Table(
    "predictions",
    metadata,
    Column("transaction_id", Uuid, ForeignKey("scored_transactions.transaction_id"), primary_key=True),
    Column("model_name", Text, primary_key=True),
    Column("model_version", Text, primary_key=True),
    Column("score", Double, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.clock_timestamp()),
)


def make_engine(url: str | URL | None = None) -> Engine:
    return create_engine(url or settings.database(), pool_pre_ping=True)
