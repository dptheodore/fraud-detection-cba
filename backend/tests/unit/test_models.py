import numpy as np
import pytest

from fraud_cba.constants import MODEL_NAMES
from fraud_cba.models.registry import load_trained


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_scores_are_in_range_and_survive_saving(world, name):
    rows = world.labels.rows("test")
    scores = world.models[name].score(world.history, rows)
    assert scores.shape == rows.shape
    assert ((scores >= 0) & (scores <= 1)).all()
    again = load_trained(name, world.artifacts).model.score(world.history, rows)
    assert np.array_equal(scores, again)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_score_does_not_depend_on_the_batch(world, name):
    rows = world.labels.rows("test")
    together = world.models[name].score(world.history, rows)
    alone = np.concatenate([world.models[name].score(world.history, rows[i : i + 1]) for i in range(20)])
    assert alone == pytest.approx(together[:20], abs=1e-5)
