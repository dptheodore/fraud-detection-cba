import numpy as np
import pytest

from fraud_cba.constants import VARIANTS
from fraud_cba.features.engineered import ENGINEERED_COLUMNS
from fraud_cba.models.registry import load_trained
from fraud_cba.models.xgb import RAW, XGBoostModel

ids = "/".join


@pytest.mark.parametrize("variant", VARIANTS, ids=ids)
def test_scores_are_in_range_and_survive_saving(world, variant):
    rows = world.labels.rows("test")
    scores = world.models[variant].score(world.history, rows)
    assert scores.shape == rows.shape
    assert ((scores >= 0) & (scores <= 1)).all()
    again = load_trained(variant[0], variant[1], world.artifacts).model.score(world.history, rows)
    assert np.array_equal(scores, again)


@pytest.mark.parametrize("variant", VARIANTS, ids=ids)
def test_score_does_not_depend_on_the_batch(world, variant):
    rows = world.labels.rows("test")
    together = world.models[variant].score(world.history, rows)
    alone = np.concatenate([world.models[variant].score(world.history, rows[i : i + 1]) for i in range(20)])
    assert alone == pytest.approx(together[:20], abs=1e-5)


@pytest.mark.parametrize("name", ["logistic-regression", "xgboost", "lstm", "lstm-focal"])
def test_engineered_features_change_engineered_scores_only(world, name):
    rows = world.labels.rows("test")[:50]
    history = world.history
    engineered = history.encoded.engineered
    assert engineered is not None
    shuffled = world.encode(world.table)
    assert shuffled.encoded.engineered is not None
    shuffled.encoded.engineered[:] = np.random.default_rng(0).permutation(engineered)
    raw, eng = world.models[(name, "raw")], world.models[(name, "engineered")]
    assert np.array_equal(raw.score(history, rows), raw.score(shuffled, rows))
    if isinstance(eng, XGBoostModel):
        # ten tiny rounds need not split on a history feature; check it was offered them
        assert eng.booster.feature_names == [*RAW, *ENGINEERED_COLUMNS]
    else:
        assert not np.allclose(eng.score(history, rows), eng.score(shuffled, rows))


def test_engineered_variants_refuse_rows_without_features(world):
    plain = world.encoder.encode(world.table)
    from fraud_cba.features.history import CardHistory

    for name in ["logistic-regression", "xgboost", "lstm"]:
        with pytest.raises(ValueError, match="engineered"):
            world.models[(name, "engineered")].score(CardHistory(plain), np.array([10]))


def test_focal_lstm_starts_at_the_fraud_rate(world):
    from fraud_cba.models.lstm import LSTMFocalModel

    model = LSTMFocalModel(world.encoder)
    model.prior_init = True
    facts = model.initialize(world.labels)
    prior = world.labels.fraud[world.labels.rows("train")].mean()
    assert facts == {"bias_init": "prior", "prior": pytest.approx(prior)}
    assert model.network.head.bias.item() == pytest.approx(np.log(prior / (1 - prior)), rel=1e-5)
    model.prior_init = False
    assert model.initialize(world.labels) == {"bias_init": "zero"}
