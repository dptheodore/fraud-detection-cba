"""No model input may hold anything later than the transaction being scored."""

from datetime import datetime, timedelta

import numpy as np
import pytest

from fraud_cba.constants import VARIANTS
from fraud_cba.features.history import CardHistory
from fraud_cba.models.lstm import supervised_steps
from tests.synthetic import table, transaction

START = datetime(2018, 1, 1, 12)


def five(tied: bool, later_amount: float = 10.0) -> list[dict]:
    """A card with five transactions, the last two of them changeable; optionally all in one minute."""
    step = timedelta(0) if tied else timedelta(hours=1)
    amounts = [10, 20, 30, later_amount, later_amount]
    return [transaction(50, START + i * step, amount=a) for i, a in enumerate(amounts)]


@pytest.mark.parametrize("tied", [False, True])
def test_third_transaction_sees_only_the_first_two_and_itself(world, tied):
    before = [transaction(40, START + timedelta(hours=i)) for i in range(3)]
    history = CardHistory(world.encoder.encode(table(before + five(tied))))
    windows = history.windows(np.array([5]), length=8)
    assert windows.length.tolist() == [3]
    assert windows.rows[0].tolist() == [3, 4, 5, -1, -1, -1, -1, -1]
    assert (windows.ids[0, 3:] == 0).all() and (windows.numeric[0, 3:] == 0).all()


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("variant", VARIANTS, ids="/".join)
def test_later_transactions_do_not_change_a_score(world, variant, tied):
    scores = [
        world.models[variant].score(world.encode(table(five(tied, later))), np.array([2]))
        for later in (10.0, 9000.0)
    ]
    assert scores[0] == scores[1]


def test_window_keeps_the_latest_transactions(world):
    windows = world.history.windows(np.array([150]), length=16)
    assert windows.rows[0].tolist() == list(range(135, 151))


@pytest.mark.parametrize("length", [8, 128])
def test_training_supervises_every_train_row_once(world, length):
    train = world.labels.split == 0
    ends, fresh = world.history.training_ends(train, length)
    rows, n = world.history.window_rows(ends, length)
    seen = np.bincount(rows[supervised_steps(rows, n, fresh)], minlength=len(train))
    assert np.array_equal(seen, train.astype(int))


def test_training_rows_after_a_hole_are_refused(world):
    train = world.labels.split == 0
    train[5] = False
    with pytest.raises(ValueError, match="prefix"):
        world.history.training_ends(train)


def test_engineered_windows_carry_each_steps_features(world):
    windows = world.history.windows(np.array([150]), length=16, engineered=True)
    engineered = world.history.encoded.engineered
    assert engineered is not None
    assert windows.numeric.shape == (1, 16, 3 + engineered.shape[1])
    assert np.array_equal(windows.numeric[0, :, 3:], engineered[135:151])
    assert np.array_equal(windows.numeric[0, :, :3], world.history.windows(np.array([150]), 16).numeric[0])
