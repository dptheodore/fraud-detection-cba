import numpy as np
import pytest

from fraud_cba.evaluation.evaluate import in_view
from fraud_cba.evaluation.metrics import (
    correct_for_weight,
    recall_at_ratio,
    threshold_at_recall,
    threshold_grid,
    threshold_table,
)


@pytest.fixture
def scored():
    rng = np.random.default_rng(1)
    fraud = rng.random(3000) < 0.05
    raw = np.clip(rng.normal(0.3 + 0.35 * fraud, 0.15), 0, 1)
    return np.round(raw, 2).astype(np.float32), fraud, rng.normal(50, 40, 3000)


def test_threshold_is_the_highest_that_reaches_the_target(scored):
    scores, fraud, _ = scored
    t = threshold_at_recall(scores, fraud, 0.8)
    assert (scores[fraud] >= t).mean() >= 0.8
    assert (scores[fraud] > t).mean() < 0.8


def test_exact_recall_is_not_rounded_up():
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    assert threshold_at_recall(scores, np.ones(5, bool), 0.8) == 0.6


def test_table_matches_counting_by_hand(scored):
    scores, fraud, amount = scored
    t = threshold_at_recall(scores, fraud, 0.8)
    table = threshold_table(scores, fraud, amount, threshold_grid(t))
    assert t in table["threshold"]
    dollars = np.maximum(amount, 0)
    for i in [0, *np.random.default_rng(0).integers(0, len(table["threshold"]), 50), -1]:
        flagged = scores.astype(np.float64) >= table["threshold"][i]
        assert table["tp"][i] == (flagged & fraud).sum()
        assert table["fp"][i] == (flagged & ~fraud).sum()
        assert table["fn"][i] == (~flagged & fraud).sum()
        assert table["tn"][i] == (~flagged & ~fraud).sum()
        assert table["fraud_caught_usd"][i] == pytest.approx(dollars[flagged & fraud].sum())
        assert table["fraud_missed_usd"][i] == pytest.approx(dollars[~flagged & fraud].sum())
        assert table["legit_flagged_usd"][i] == pytest.approx(dollars[flagged & ~fraud].sum())


def test_grid_holds_every_four_decimal_threshold():
    assert np.isin([0.0, 0.1234, 0.5, 0.9999, 1.0], threshold_grid()).all()


def test_fraud_caught_at_ratio():
    # Scores high to low: fraud, legit x 2, fraud, then legit. At 1:1 the list may hold 2 of each.
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.1])
    fraud = np.array([True, False, False, True, False, True])
    assert recall_at_ratio(scores, fraud, 1) == pytest.approx(1.0)
    assert recall_at_ratio(scores, fraud, 0.5) == pytest.approx(1 / 3)


def test_ties_are_never_split():
    scores = np.array([0.9, 0.5, 0.5, 0.5])
    assert recall_at_ratio(scores, np.array([True, True, False, False]), 0.5) == 0.5


def test_weight_correction():
    assert correct_for_weight(0.5, 233) == pytest.approx(1 / 234)
    assert correct_for_weight(0.0, 233) == 0
    assert correct_for_weight(1.0, 233) == 1


def test_headline_view_drops_easy_fraud_and_keeps_all_legit(world):
    labels = world.labels
    rows = labels.rows("test")
    keep = in_view(labels, rows, "headline")
    assert keep[~labels.fraud[rows]].all()
    assert set(labels.scenario[rows][keep & labels.fraud[rows]]) <= {3, 4, 8}
    assert set(labels.scenario[rows][~keep]) <= {1, 13}
    assert in_view(labels, rows, "all").all()
