from datetime import datetime, timedelta

import numpy as np
import pytest

from fraud_cba.features.encode import FIELDS, HASH_BUCKETS, Encoder
from tests.synthetic import table, transaction

START = datetime(2017, 1, 2, 9, 30)  # a Monday


def column(field: str) -> int:
    return FIELDS.index(field)


def test_vocabulary_comes_from_train_rows_only():
    rows = [transaction(0, START + timedelta(minutes=i)) for i in range(10)]
    rows += [transaction(0, START + timedelta(days=1, minutes=i), mcc=9999, amount=1e6) for i in range(10)]
    train = np.arange(20) < 10
    encoder = Encoder.fit(table(rows), train, min_count=5)
    assert encoder.vocab["mcc"] == ["5411"]
    assert encoder.amount_mean == pytest.approx(np.log1p(25.5))
    assert encoder.gap_mean == pytest.approx(np.log1p(60))


def test_rare_and_unseen_values_share_hashed_ids(world):
    encoder = world.encoder
    rows = [transaction(0, START, merchant_id=-7, merchant_city="Atlantis", mcc=1)]
    ids = encoder.encode(table(rows)).ids[0]
    for field in ("merchant", "city", "mcc"):
        known = len(encoder.vocab[field])
        assert known < ids[column(field)] <= known + HASH_BUCKETS[field]


def test_every_id_is_in_range_and_never_padding(world):
    ids = world.history.encoded.ids
    for field, size in world.encoder.sizes.items():
        assert ids[:, column(field)].min() >= 1
        assert ids[:, column(field)].max() < size


def test_hour_and_day_of_week(world):
    rows = [transaction(0, START), transaction(0, datetime(2017, 1, 8, 23, 59))]
    ids = world.encoder.encode(table(rows)).ids
    assert ids[:, column("hour")].tolist() == [10, 24]
    assert ids[:, column("dow")].tolist() == [1, 7]


def test_gap_restarts_with_each_card(world):
    rows = [transaction(0, START), transaction(0, START + timedelta(hours=1)), transaction(10, START)]
    encoded = world.encoder.encode(table(rows))
    assert encoded.first.tolist() == [True, False, True]
    expected = (np.log1p(3600) - world.encoder.gap_mean) / world.encoder.gap_std
    assert encoded.gap.tolist() == pytest.approx([0, expected, 0])


def test_unsorted_rows_are_refused(world):
    with pytest.raises(ValueError, match="sorted"):
        world.encoder.encode(table([transaction(0, START), transaction(0, START - timedelta(days=1))]))


def test_save_and_load(world, tmp_path):
    world.encoder.save(tmp_path / "encoder.json")
    assert Encoder.load(tmp_path / "encoder.json") == world.encoder
