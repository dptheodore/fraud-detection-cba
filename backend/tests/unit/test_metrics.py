import numpy as np
import pytest

from fraud_cba.evaluation.evaluate import in_view, saved_scores, summarize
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
    declined = np.random.default_rng(2).random(len(scores)) < 0.3
    t = threshold_at_recall(scores, fraud, 0.8)
    table = threshold_table(scores, fraud, declined, amount, threshold_grid(t))
    assert t in table["threshold"]
    dollars = np.maximum(amount, 0)
    everything = np.ones(len(scores), bool)
    for i in [0, *np.random.default_rng(0).integers(0, len(table["threshold"]), 50), -1]:
        flagged = scores.astype(np.float64) >= table["threshold"][i]
        for suffix, rows in (("", everything), ("_approved", ~declined), ("_declined", declined)):
            cells = {
                "tp": flagged & fraud & rows,
                "fp": flagged & ~fraud & rows,
                "fn": ~flagged & fraud & rows,
                "tn": ~flagged & ~fraud & rows,
            }
            for name, cell in cells.items():
                assert table[name + suffix][i] == cell.sum()
            if suffix:
                for name, cell in (("fraud_caught", "tp"), ("fraud_missed", "fn"), ("legit_flagged", "fp")):
                    expected = pytest.approx(dollars[cells[cell]].sum(), abs=1e-6)
                    assert table[f"{name}_usd{suffix}"][i] == expected


def test_declined_means_the_transaction_has_an_error_code(world):
    errors = world.table["errors"].to_pylist()
    assert world.labels.declined.tolist() == [e != "" for e in errors]
    assert world.labels.declined.any()


def test_artifacts_can_be_rebuilt_from_saved_scores(world, tmp_path):
    scores = saved_scores(world.labels, world.artifacts.parent / "scores" / "xgboost" / "engineered")
    summarize(scores, world.labels, tmp_path)
    for name in ("metrics.json", "curve.parquet"):
        assert (tmp_path / name).read_bytes() == (
            world.artifacts / "xgboost" / "engineered" / name
        ).read_bytes()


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


def test_platt_keeps_order_and_calibrates():
    from fraud_cba.evaluation.metrics import fit_platt, to_probability

    rng = np.random.default_rng(0)
    fraud = rng.random(20_000) < 0.05
    # scores that overstate fraud the way a weighted loss does
    scores = np.clip(np.where(fraud, rng.beta(6, 2, len(fraud)), rng.beta(2, 4, len(fraud))), 1e-4, 1 - 1e-4)
    spec = {"method": "platt", **fit_platt(scores, fraud)}
    probability = np.array([to_probability(float(s), spec) for s in scores[:2000]])
    assert np.all(np.diff(probability[np.argsort(scores[:2000])]) >= -1e-12)
    assert probability.mean() == pytest.approx(fraud[:2000].mean(), abs=0.02)


def test_prior_correction_is_the_weight_undone():
    from fraud_cba.evaluation.metrics import correct_for_weight, to_probability

    spec = {"method": "prior-correction", "weight": 233.0}
    assert to_probability(0.5, spec) == correct_for_weight(0.5, 233.0) == pytest.approx(1 / 234)
    with pytest.raises(ValueError, match="unknown"):
        to_probability(0.5, {"method": "magic"})
