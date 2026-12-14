from dataclasses import replace

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import inspect, select, text

from fraud_cba.data.load import COLUMNS, load_files
from fraud_cba.db import metadata, transactions

pytestmark = pytest.mark.integration


def test_migrations_match_the_tables_and_can_be_undone(engine, alembic_config):
    with engine.connect() as connection:
        assert compare_metadata(MigrationContext.configure(connection), metadata) == []
    command.downgrade(alembic_config, "base")
    assert inspect(engine).get_table_names() == ["alembic_version"]
    command.upgrade(alembic_config, "head")


def test_loaded_rows_equal_the_files(loaded, world):
    with loaded.connect() as connection:
        rows = connection.execute(select(transactions).order_by(transactions.c.row_id)).mappings().all()
    source = world.table.to_pylist()
    assert len(rows) == len(source)
    for row, original in zip(rows, source, strict=True):
        for column, name in COLUMNS.items():
            assert row[column] == original[name], (row["row_id"], column)


def test_loading_twice_changes_nothing(loaded, files, expected):
    assert not load_files(loaded, files, expected)


def test_a_load_with_wrong_counts_leaves_nothing_behind(engine, files, expected):
    wrong = replace(expected, rows={**expected.rows, "train": 1})
    with pytest.raises(RuntimeError, match="expected"):
        load_files(engine, files, wrong)
    with engine.connect() as connection:
        assert connection.execute(text("SELECT count(*) FROM transactions")).scalar() == 0
