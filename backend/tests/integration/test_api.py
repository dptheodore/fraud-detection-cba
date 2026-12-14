import shutil
from datetime import datetime, timedelta
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, func, select

from fraud_cba.api.main import create_app
from fraud_cba.api.scoring import SCHEMA, card_history
from fraud_cba.constants import MODEL_NAMES, WINDOW
from fraud_cba.db import predictions, scored_transactions, transactions
from fraud_cba.features.history import CardHistory

pytestmark = pytest.mark.integration

NEW_CARD = 999_990


def body(**changes):
    return {
        "card": NEW_CARD,
        "timestamp": "2020-03-01T12:00:00",
        "amount": 42.0,
        "use_chip": "Chip Transaction",
        "mcc": 5411,
        "merchant_id": "3527213246127876953",
        "merchant_city": "La Verne",
        "merchant_state": "CA",
        **changes,
    }


def count(engine, table):
    with engine.connect() as connection:
        return connection.execute(select(func.count()).select_from(table)).scalar()


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_models(client):
    models = client.get("/models").json()
    assert [m["name"] for m in models] == list(MODEL_NAMES)
    for model in models:
        assert model["status"] == "trained"
        assert set(model["metrics"]) == {"headline", "all"}


@pytest.mark.parametrize("name", MODEL_NAMES)
@pytest.mark.parametrize("threshold", [None, 0.0, 0.25, 0.5, 1.0])
@pytest.mark.parametrize("view", ["headline", "all"])
def test_metrics_match_the_scores(client, world, name, threshold, view):
    query = {"view": view} | ({} if threshold is None else {"threshold": threshold})
    got = client.get(f"/models/{name}/metrics", params=query).json()
    rows = world.labels.rows("test")
    if view == "headline":
        rows = rows[world.labels.headline[rows]]
    fraud = world.labels.fraud[rows]
    used = got["operating_threshold"] if threshold is None else threshold
    assert got["threshold_used"] == used
    flagged = world.models[name].score(world.history, rows).astype(np.float64) >= used
    assert got["confusion"] == {
        "true_positives": (flagged & fraud).sum(),
        "false_positives": (flagged & ~fraud).sum(),
        "false_negatives": (~flagged & fraud).sum(),
        "true_negatives": (~flagged & ~fraud).sum(),
    }
    recalls = [p["recall"] for p in got["pr_curve"]]
    assert recalls == sorted(recalls) and recalls[-1] == 1


def test_unknown_model_is_404(client):
    assert client.get("/models/oracle/metrics").status_code == 404
    assert client.post("/predict/oracle", json=body()).status_code == 404


@pytest.mark.parametrize(
    "query", ["threshold=2.0", "threshold=-0.1", "threshold=nan", "threshold=x", "view=x"]
)
def test_bad_metric_queries_are_422(client, query):
    assert client.get(f"/models/xgboost/metrics?{query}").status_code == 422


@pytest.mark.parametrize(
    "changes",
    [
        {"amount": "NaN"},
        {"amount": "Infinity"},
        {"amount": None},
        {"timestamp": "2020-03-01T12:00:00Z"},
        {"timestamp": "yesterday"},
        {"use_chip": "Telepathy"},
        {"mcc": -1},
        {"merchant_id": str(2**63)},
        {"merchant_city": "a\x00b"},
        {"card": -5},
        {"transaction_id": "not-a-uuid"},
        {"surprise": 1},
    ],
)
def test_bad_transactions_are_422_and_not_saved(client, loaded, changes):
    assert client.post("/predict/xgboost", json=body(**changes)).status_code == 422
    assert count(loaded, scored_transactions) == 0


@pytest.mark.parametrize(
    "field", ["card", "timestamp", "amount", "use_chip", "mcc", "merchant_id", "merchant_city"]
)
def test_missing_fields_are_422(client, field):
    incomplete = body()
    del incomplete[field]
    assert client.post("/predict/xgboost", json=incomplete).status_code == 422


def test_untrained_model_is_listed_but_503(loaded, world, tmp_path):
    for name in ("logistic-regression", "xgboost"):
        shutil.copytree(world.artifacts / name, tmp_path / name)
    with TestClient(create_app(loaded, tmp_path)) as client:
        assert client.get("/models").json()[2]["status"] == "untrained"
        assert client.get("/models/lstm/metrics").status_code == 503
        assert client.post("/predict/lstm", json=body()).status_code == 503


def test_first_transaction_becomes_history(client):
    first = client.post("/predict/lstm", json=body()).json()
    assert first["is_first_transaction"] and first["history_length"] == 0
    second = client.post("/predict/lstm", json=body(timestamp="2020-03-01T12:05:00")).json()
    assert not second["is_first_transaction"] and second["history_length"] == 1
    assert second["score"] != first["score"]


def test_transactions_after_the_one_scored_are_not_history(client):
    client.post("/predict/lstm", json=body())
    earlier = client.post("/predict/lstm", json=body(timestamp="2020-02-29T12:00:00")).json()
    assert earlier["is_first_transaction"]


def test_one_transaction_through_every_model(client, loaded):
    request = body(transaction_id=str(uuid4()))
    for name in MODEL_NAMES:
        answer = client.post(f"/predict/{name}", json=request).json()
        assert answer["is_first_transaction"]
        assert answer["is_flagged"] == (answer["score"] >= answer["threshold"])
        assert answer["fraud_probability"] <= answer["score"]
    assert count(loaded, scored_transactions) == 1
    assert count(loaded, predictions) == 3


def test_scoring_again_later_gives_the_same_answer(client):
    request = body(transaction_id=str(uuid4()))
    before = client.post("/predict/lstm", json=request).json()
    client.post("/predict/lstm", json=body(amount=900))  # same card, same minute
    assert client.post("/predict/lstm", json=request).json() == before


def test_reusing_an_id_for_another_transaction_is_409(client, loaded):
    request = body(transaction_id=str(uuid4()))
    client.post("/predict/xgboost", json=request)
    assert client.post("/predict/xgboost", json=request | {"amount": 43}).status_code == 409
    assert count(loaded, predictions) == 1


def test_benchmark_rows_never_change(client, loaded, world):
    client.post("/predict/xgboost", json=body(card=0))
    assert count(loaded, transactions) == world.table.num_rows


@pytest.mark.parametrize("name", MODEL_NAMES)
@pytest.mark.parametrize("position", [0, 1, 60, WINDOW - 1, WINDOW, 199])
def test_predict_matches_training(client, loaded, world, name, position):
    """/predict on a card's n-th transaction gives what the offline pipeline gives for that row."""
    card = 30
    row = int(np.flatnonzero(world.history.encoded.card == card)[position])
    with loaded.begin() as connection:
        connection.execute(
            delete(transactions).where(transactions.c.card == card, transactions.c.row_id >= row)
        )
    original = world.table.slice(row, 1).to_pylist()[0]
    request = {c: original[c] for c in SCHEMA.names} | {
        "timestamp": original["timestamp"].isoformat(),
        "merchant_id": str(original["merchant_id"]),
    }
    answer = client.post(f"/predict/{name}", json=request).json()
    assert answer["history_length"] == min(position, WINDOW - 1)
    assert answer["score"] == pytest.approx(
        world.models[name].score(world.history, np.array([row]))[0], abs=1e-6
    )


@pytest.mark.parametrize("position", [1, WINDOW, 199])
def test_predict_encodes_exactly_what_training_encodes(loaded, world, position):

    card = 30
    row = int(np.flatnonzero(world.history.encoded.card == card)[position])
    with loaded.begin() as connection:
        connection.execute(
            delete(transactions).where(transactions.c.card == card, transactions.c.row_id >= row)
        )
        original = world.table.slice(row, 1).to_pylist()[0]
        earlier = card_history(
            connection, card, original["timestamp"], datetime.now().astimezone() + timedelta(days=1)
        )
    rows = [*earlier, {c: original[c] for c in SCHEMA.names}]
    served = CardHistory(world.encoder.encode(pa.Table.from_pylist(rows, schema=SCHEMA)))
    online = served.windows(np.array([len(rows) - 1]))
    offline = world.history.windows(np.array([row]))
    assert np.array_equal(online.ids, offline.ids)
    assert np.array_equal(online.numeric, offline.numeric)
