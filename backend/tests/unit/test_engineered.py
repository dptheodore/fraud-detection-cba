"""Engineered history features: windows, leakage, and a brute-force reference to compare against."""

from pathlib import Path

import numpy as np
import pytest

from fraud_cba.features.engineered import (
    COUNT_WINDOWS,
    CYCLICAL,
    DAY,
    ENGINEERED_COLUMNS,
    FEATURE_VERSION,
    HOUR,
    ROLLING_WINDOWS,
    VELOCITY_BASE,
    FeatureScaler,
    compute,
)

COL = {name: i for i, name in enumerate(ENGINEERED_COLUMNS)}


def reference(card: np.ndarray, ts: np.ndarray, amount: np.ndarray) -> np.ndarray:
    """The definition, one row at a time: earlier rows of the card in [t - w, t)."""
    out = np.zeros((len(card), len(ENGINEERED_COLUMNS)))
    for i in range(len(card)):
        same = card == card[i]

        def window(seconds: int, i: int = i, same: np.ndarray = same) -> np.ndarray:
            return amount[same & (ts >= ts[i] - seconds) & (ts < ts[i])]

        for w, s in COUNT_WINDOWS.items():
            out[i, COL[f"count_{w}"]] = len(window(s))
            out[i, COL[f"sum_{w}"]] = window(s).sum()
        base = window(VELOCITY_BASE).sum()
        out[i, COL["velocity_ratio"]] = window(HOUR).sum() / (base / 720) if base > 0 else 0.0
        for w, s in ROLLING_WINDOWS.items():
            values = window(s)
            out[i, COL[f"mean_{w}"]] = values.mean() if len(values) else 0.0
            out[i, COL[f"median_{w}"]] = np.median(values) if len(values) else 0.0
            out[i, COL[f"std_{w}"]] = values.std(ddof=1) if len(values) > 1 else 0.0
    return out


def card_rows(*minutes: float, amounts: list[float] | None = None):
    ts = (np.asarray(minutes) * 60).astype(np.int64) + 1_500_000_000
    amount = np.asarray(amounts if amounts is not None else [10.0 * (i + 1) for i in range(len(ts))])
    return np.zeros(len(ts), np.int64), ts, amount


def test_third_transaction_uses_only_the_first_two():
    card, ts, amount = card_rows(0, 10, 20, 30, 40)
    third = compute(card, ts, amount)[2]
    assert third[COL["count_1h"]] == 2
    assert third[COL["sum_1h"]] == pytest.approx(30.0)
    assert third[COL["mean_24h"]] == pytest.approx(15.0)
    assert third[COL["median_24h"]] == pytest.approx(15.0)
    assert np.array_equal(third, compute(card[:3], ts[:3], amount[:3])[2])


def test_later_transactions_do_not_change_earlier_features():
    card, ts, amount = card_rows(0, 10, 20, 30, 40)
    before = compute(card, ts, amount)[:3]
    changed = amount.copy()
    changed[2:] = [9_999.0, -50.0, 0.01]  # the third's own amount must not matter either
    after = compute(card, ts, changed)[:3]
    assert np.array_equal(before[:2], after[:2])
    history_columns = [COL[c] for c in ENGINEERED_COLUMNS if c not in CYCLICAL]
    assert np.array_equal(before[2, history_columns], after[2, history_columns])


def test_window_includes_exactly_one_hour_but_not_one_minute_more():
    card, ts, amount = card_rows(0, 1, 61, amounts=[100.0, 7.0, 1.0])
    last = compute(card, ts, amount)[2]
    assert last[COL["count_1h"]] == 1  # minute 1 is exactly 60 minutes before minute 61; minute 0 is 61
    assert last[COL["sum_1h"]] == pytest.approx(7.0)
    assert last[COL["mean_24h"]] == pytest.approx(53.5)


def test_same_minute_transactions_never_see_each_other():
    card, ts, amount = card_rows(0, 5, 5, 5)
    features = compute(card, ts, amount)
    assert features[1:, COL["count_1h"]].tolist() == [1, 1, 1]
    assert np.array_equal(features[1], features[3])


def test_first_transaction_gets_defaults():
    card, ts, amount = card_rows(0)
    first = compute(card, ts, amount)[0]
    history_columns = [COL[c] for c in ENGINEERED_COLUMNS if c not in CYCLICAL]
    assert not first[history_columns].any()


def test_cards_do_not_share_windows():
    ts = np.array([0, 60, 120], np.int64)
    features = compute(np.array([1, 2, 2]), ts, np.array([500.0, 1.0, 2.0]))
    assert features[1, COL["count_1h"]] == 0
    assert features[2, COL["sum_1h"]] == pytest.approx(1.0)


def test_emptied_windows_are_exactly_zero():
    card, ts, amount = card_rows(0, 1, 2, 60 * 24 * 40, amounts=[0.1, 1e7, 0.3, 5.0])
    last = compute(card, ts, amount)[3]
    history_columns = [COL[c] for c in ENGINEERED_COLUMNS if c not in CYCLICAL]
    assert not last[history_columns].any()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_the_brute_force_definition(seed: int):
    rng = np.random.default_rng(seed)
    cards, ts, amounts = [], [], []
    for card in range(4):
        n = int(rng.integers(1, 120))
        gaps = rng.choice([0, 60, 600, HOUR, HOUR + 60, DAY, 3 * DAY, 20 * DAY], size=n)
        ts.append(1_500_000_000 + np.cumsum(gaps))
        cards.append(np.full(n, card))
        amounts.append(np.round(rng.lognormal(3, 1.5, n) * rng.choice([1, -1], n, p=[0.95, 0.05]), 2))
    card, timestamp, amount = np.concatenate(cards), np.concatenate(ts), np.concatenate(amounts)
    got = compute(card, timestamp, amount)
    want = reference(card, timestamp, amount)
    history_columns = [COL[c] for c in ENGINEERED_COLUMNS if c not in CYCLICAL]
    np.testing.assert_allclose(got[:, history_columns], want[:, history_columns], rtol=1e-5, atol=1e-4)


def test_a_card_seen_from_its_last_30_days_gives_the_same_last_row():
    """What /predict does: compute from the lookback window only, and keep the last row."""
    rng = np.random.default_rng(3)
    ts = 1_500_000_000 + np.cumsum(rng.choice([60, HOUR, DAY], size=400))
    amount = np.round(rng.lognormal(3, 1, 400), 2)
    card = np.zeros(400, np.int64)
    full = compute(card, ts, amount)[-1]
    recent = ts >= ts[-1] - 30 * DAY
    window = compute(card[recent], ts[recent], amount[recent])[-1]
    np.testing.assert_allclose(window, full, rtol=1e-6, atol=1e-5)


def test_cyclical_time_puts_midnight_next_to_one_minute_before():
    midnight = 1_500_076_800  # a multiple of a day
    card = np.array([0, 1, 2])
    ts = np.array([midnight - 60, midnight, midnight + 12 * HOUR])
    features = compute(card, ts, np.ones(3))[:, [COL["hour_sin"], COL["hour_cos"]]]
    assert np.linalg.norm(features[0] - features[1]) < 0.01
    assert np.linalg.norm(features[1] - features[2]) == pytest.approx(2.0, abs=1e-4)
    assert np.allclose(np.linalg.norm(features, axis=1), 1.0)


def test_unsorted_rows_are_refused():
    with pytest.raises(ValueError, match="sorted"):
        compute(np.array([0, 0]), np.array([120, 60]), np.ones(2))
    with pytest.raises(ValueError, match="sorted"):
        compute(np.array([1, 0]), np.array([60, 120]), np.ones(2))


def test_scaler_learns_from_train_rows_only(tmp_path: Path):
    rng = np.random.default_rng(0)
    features = rng.lognormal(2, 1, (100, len(ENGINEERED_COLUMNS))).astype(np.float32)
    train = np.arange(100) < 60
    scaler = FeatureScaler.fit(features, train)
    poisoned = features.copy()
    poisoned[~train] = 1e9
    assert FeatureScaler.fit(poisoned, train) == scaler
    scaled = scaler.transform(features[train])
    logged = [COL[c] for c in ENGINEERED_COLUMNS if c not in CYCLICAL]
    np.testing.assert_allclose(scaled[:, logged].mean(axis=0), 0.0, atol=1e-4)
    cyclical = [COL[c] for c in CYCLICAL]
    np.testing.assert_allclose(scaled[:, cyclical], features[train][:, cyclical], rtol=1e-6)
    scaler.save(tmp_path / "features.json")
    assert FeatureScaler.load(tmp_path / "features.json") == scaler


def test_scaler_refuses_features_of_another_version():
    scaler = FeatureScaler(mean=[0.0] * len(ENGINEERED_COLUMNS), std=[1.0] * len(ENGINEERED_COLUMNS))
    assert scaler.feature_version == FEATURE_VERSION
    stale = FeatureScaler(scaler.mean, scaler.std, feature_version="0" * 12)
    with pytest.raises(ValueError, match="features"):
        stale.transform(np.zeros((1, len(ENGINEERED_COLUMNS)), np.float32))
