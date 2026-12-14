"""Transactions from the dataset, and the ones /predict scores."""

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def transaction_columns() -> list[sa.Column]:
    return [
        sa.Column("card", sa.BigInteger, nullable=False),
        sa.Column("timestamp", sa.DateTime(timezone=False), nullable=False),
        sa.Column("amount", sa.Double, nullable=False),
        sa.Column("use_chip", sa.Text, nullable=False),
        sa.Column("mcc", sa.Integer, nullable=False),
        sa.Column("merchant_id", sa.BigInteger, nullable=False),
        sa.Column("merchant_city", sa.Text, nullable=False),
        sa.Column("merchant_state", sa.Text, nullable=False),
        sa.Column("errors", sa.Text, nullable=False),
    ]


def created_at() -> sa.Column:
    return sa.Column(
        "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.clock_timestamp()
    )


def upgrade() -> None:
    op.create_table(
        "scenarios",
        sa.Column("scenario_id", sa.SmallInteger, autoincrement=False, nullable=False),
        sa.Column("name", sa.Text, nullable=False),
        sa.PrimaryKeyConstraint("scenario_id", name="pk_scenarios"),
    )
    op.create_table(
        "transactions",
        sa.Column("row_id", sa.BigInteger, autoincrement=False, nullable=False),
        sa.Column("user_id", sa.Integer, nullable=False),
        sa.Column("card_index", sa.SmallInteger, nullable=False),
        *transaction_columns(),
        sa.Column("is_fraud", sa.Boolean, nullable=False),
        sa.Column("scenario_id", sa.SmallInteger, nullable=False),
        sa.Column("origin", sa.Text, nullable=False),
        sa.Column("split", sa.Text, nullable=False),
        sa.Column("episode", sa.Integer, nullable=False),
        sa.Column("is_probe", sa.Boolean, nullable=False),
        sa.PrimaryKeyConstraint("row_id", name="pk_transactions"),
        sa.ForeignKeyConstraint(
            ["scenario_id"], ["scenarios.scenario_id"], name="fk_transactions_scenario_id"
        ),
    )
    op.create_index("ix_transactions_card_timestamp_row_id", "transactions", ["card", "timestamp", "row_id"])
    op.create_table(
        "scored_transactions",
        sa.Column("transaction_id", sa.Uuid, nullable=False),
        *transaction_columns(),
        created_at(),
        sa.PrimaryKeyConstraint("transaction_id", name="pk_scored_transactions"),
    )
    op.create_index("ix_scored_transactions_card_timestamp", "scored_transactions", ["card", "timestamp"])
    op.create_table(
        "predictions",
        sa.Column("transaction_id", sa.Uuid, nullable=False),
        sa.Column("model_name", sa.Text, nullable=False),
        sa.Column("model_version", sa.Text, nullable=False),
        sa.Column("score", sa.Double, nullable=False),
        created_at(),
        sa.PrimaryKeyConstraint("transaction_id", "model_name", "model_version", name="pk_predictions"),
        sa.ForeignKeyConstraint(
            ["transaction_id"],
            ["scored_transactions.transaction_id"],
            name="fk_predictions_transaction_id",
        ),
    )


def downgrade() -> None:
    for table in ("predictions", "scored_transactions", "transactions", "scenarios"):
        op.drop_table(table)
