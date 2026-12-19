"""Engineered features: a table of them for the dataset's rows, columns of them on scored rows, and a
feature set on each prediction.

The column names are written out, not imported, so this migration stays what it was when later
feature code changes.
"""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

FEATURES = (
    "count_1h",
    "count_6h",
    "count_24h",
    "count_48h",
    "count_168h",
    "sum_1h",
    "sum_6h",
    "sum_24h",
    "sum_48h",
    "sum_168h",
    "velocity_ratio",
    "mean_24h",
    "median_24h",
    "std_24h",
    "mean_7d",
    "median_7d",
    "std_7d",
    "mean_30d",
    "median_30d",
    "std_30d",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
)


def upgrade() -> None:
    op.create_table(
        "transaction_features",
        sa.Column("row_id", sa.BigInteger, autoincrement=False, nullable=False),
        *(sa.Column(name, sa.REAL, nullable=False) for name in FEATURES),
        sa.PrimaryKeyConstraint("row_id", name="pk_transaction_features"),
        sa.ForeignKeyConstraint(
            ["row_id"], ["transactions.row_id"], name="fk_transaction_features_row_id", ondelete="CASCADE"
        ),
    )
    op.create_table(
        "feature_meta",
        sa.Column("id", sa.SmallInteger, autoincrement=False, nullable=False),
        sa.Column("feature_version", sa.Text, nullable=False),
        sa.Column("rows", sa.BigInteger, nullable=False),
        sa.Column(
            "computed_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.clock_timestamp(),
        ),
        sa.CheckConstraint("id = 1", name="ck_feature_meta_one_row"),
        sa.PrimaryKeyConstraint("id", name="pk_feature_meta"),
    )
    for name in FEATURES:
        op.add_column("scored_transactions", sa.Column(name, sa.REAL, nullable=True))
    # Predictions made before V2 used raw features.
    op.add_column("predictions", sa.Column("feature_set", sa.Text, nullable=False, server_default="raw"))
    op.drop_constraint("pk_predictions", "predictions", type_="primary")
    op.create_primary_key(
        "pk_predictions", "predictions", ["transaction_id", "model_name", "feature_set", "model_version"]
    )


def downgrade() -> None:
    # Engineered predictions have no place in the old key.
    op.execute("DELETE FROM predictions WHERE feature_set <> 'raw'")
    op.drop_constraint("pk_predictions", "predictions", type_="primary")
    op.create_primary_key("pk_predictions", "predictions", ["transaction_id", "model_name", "model_version"])
    op.drop_column("predictions", "feature_set")
    for name in FEATURES:
        op.drop_column("scored_transactions", name)
    op.drop_table("feature_meta")
    op.drop_table("transaction_features")
