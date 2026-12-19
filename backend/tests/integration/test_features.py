"""The transaction_features table must hold exactly what training computes, and say when it does not."""

import numpy as np
import pytest
from sqlalchemy import func, select, text, update

from fraud_cba.data.features import load_features, stored_version, verify
from fraud_cba.db import feature_meta, transaction_features
from fraud_cba.features.engineered import ENGINEERED_COLUMNS, FEATURE_VERSION

pytestmark = pytest.mark.integration


def stored(engine) -> np.ndarray:
    query = select(*(transaction_features.c[c] for c in ENGINEERED_COLUMNS)).order_by(
        transaction_features.c.row_id
    )
    with engine.connect() as connection:
        return np.asarray(connection.execute(query).all(), dtype=np.float32)


def test_table_holds_the_training_features(loaded, world):
    assert np.array_equal(stored(loaded), world.features)
    with loaded.connect() as connection:
        assert stored_version(connection) == FEATURE_VERSION
        meta = connection.execute(select(feature_meta)).mappings().one()
    assert meta["rows"] == world.table.num_rows


def test_loading_twice_changes_nothing(loaded, files):
    before = stored(loaded)
    assert not load_features(loaded, files)
    assert np.array_equal(stored(loaded), before)


def test_features_of_another_version_are_replaced(loaded, files, world):
    with loaded.begin() as connection:
        connection.execute(update(feature_meta).values(feature_version="000000000000"))
        connection.execute(update(transaction_features).values(sum_1h=-1.0))
    assert load_features(loaded, files)
    assert np.array_equal(stored(loaded), world.features)


def test_features_need_the_transactions_first(engine, files):
    with pytest.raises(RuntimeError, match="transactions first"):
        load_features(engine, files)


def test_verify_passes_on_a_good_table(loaded):
    assert verify(loaded, sample=100) == []


def test_verify_finds_a_changed_value(loaded, world):
    with loaded.begin() as connection:
        connection.execute(
            text("UPDATE transaction_features SET median_7d = median_7d + 5 WHERE row_id = 150")
        )
    problems = verify(loaded, sample=100)
    assert len(problems) == 1 and problems[0].startswith("median_7d: 1 of") and "row_id 150" in problems[0]


def test_verify_finds_missing_rows_and_old_versions(loaded):
    with loaded.begin() as connection:
        connection.execute(text("DELETE FROM transaction_features WHERE row_id < 10"))
        connection.execute(update(feature_meta).values(feature_version="000000000000"))
        assert connection.execute(select(func.count()).select_from(transaction_features)).scalar() > 0
    problems = verify(loaded, sample=100)
    assert any("000000000000" in p for p in problems)
    assert any("10 transactions have no stored features" in p for p in problems)


def test_verify_on_an_empty_table(transactions_only):
    assert verify(transactions_only) == ["transaction_features has not been filled"]
