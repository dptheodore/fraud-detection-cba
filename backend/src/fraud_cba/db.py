"""Tables and connections. Alembic's migrations are what actually creates the tables."""

from sqlalchemy import (
    REAL,
    URL,
    BigInteger,
    Boolean,
    CheckConstraint,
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
from fraud_cba.features.engineered import ENGINEERED_COLUMNS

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


def _feature_columns(nullable: bool) -> list[Column]:
    """Unscaled engineered features (features/engineered.py), as of when the row was stored."""
    return [Column(name, REAL, nullable=nullable) for name in ENGINEERED_COLUMNS]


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

# Filled by the loader from the same code training uses; feature_meta says which version of it.
transaction_features = Table(
    "transaction_features",
    metadata,
    Column(
        "row_id",
        BigInteger,
        ForeignKey("transactions.row_id", ondelete="CASCADE"),
        primary_key=True,
        autoincrement=False,
    ),
    *_feature_columns(nullable=False),
)

feature_meta = Table(
    "feature_meta",
    metadata,
    Column("id", SmallInteger, primary_key=True, autoincrement=False),
    Column("feature_version", Text, nullable=False),
    Column("rows", BigInteger, nullable=False),
    Column("computed_at", DateTime(timezone=True), nullable=False, server_default=func.clock_timestamp()),
    CheckConstraint("id = 1", name="ck_feature_meta_one_row"),
)

scored_transactions = Table(
    "scored_transactions",
    metadata,
    Column("transaction_id", Uuid, primary_key=True),
    *_transaction_columns(),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.clock_timestamp()),
    # computed when the transaction is first scored, from what had been saved before it
    *_feature_columns(nullable=True),
    Index(None, "card", "timestamp"),
)

predictions = Table(
    "predictions",
    metadata,
    Column("transaction_id", Uuid, ForeignKey("scored_transactions.transaction_id"), primary_key=True),
    Column("model_name", Text, primary_key=True),
    Column("feature_set", Text, primary_key=True, server_default="raw"),
    Column("model_version", Text, primary_key=True),
    Column("score", Double, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.clock_timestamp()),
)


def make_engine(url: str | URL | None = None) -> Engine:
    return create_engine(url or settings.database(), pool_pre_ping=True)
