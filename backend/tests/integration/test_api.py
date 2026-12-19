import shutil
from datetime import datetime, timedelta
from uuid import UUID, uuid4

import numpy as np
import pyarrow as pa
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, func, select, update

from fraud_cba.api.main import create_app
from fraud_cba.api.scoring import SCHEMA, card_history
from fraud_cba.constants import FEATURE_SETS, MODEL_NAMES, VARIANTS, WINDOW
from fraud_cba.db import feature_meta, predictions, scored_transactions, transactions
from fraud_cba.features.engineered import ENGINEERED_COLUMNS, FEATURE_VERSION
from fraud_cba.features.history import CardHistory
from fraud_cba.models.base import fraud_weight

pytestmark = pytest.mark.integration

NEW_CARD = 999_990
ids = "/".join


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
    assert client.get("/health").json() == {
        "status": "ok",
        "features": "current",
        "feature_version": FEATURE_VERSION,
    }


def test_models(client, world):
    models = client.get("/models").json()
    assert [m["name"] for m in models] == list(MODEL_NAMES)
    for model in models:
        assert set(model["variants"]) == set(FEATURE_SETS)
        for variant in model["variants"].values():
            assert variant["status"] == "trained"
            assert set(variant["metrics"]) == {"headline", "all"}
            if model["name"] == "lstm-focal":
                assert variant["loss"] == {"kind": "focal", "fraud_weight": None, "gamma": 2.0, "alpha": 0.5}
            else:
                assert variant["loss"]["kind"] == "weighted-cross-entropy"
                assert variant["loss"]["fraud_weight"] == pytest.approx(fraud_weight(world.labels))


@pytest.mark.parametrize("variant", VARIANTS, ids=ids)
@pytest.mark.parametrize("threshold", [None, 0.0, 0.25, 0.5, 1.0])
@pytest.mark.parametrize("view", ["headline", "all"])
def test_metrics_match_the_scores(client, world, variant, threshold, view):
    name, feature_set = variant
    query = {"view": view, "feature_set": feature_set} | (
        {} if threshold is None else {"threshold": threshold}
    )
    got = client.get(f"/models/{name}/metrics", params=query).json()
    assert got["feature_set"] == feature_set
    rows = world.labels.rows("test")
    if view == "headline":
        rows = rows[world.labels.headline[rows]]
    fraud = world.labels.fraud[rows]
    used = got["operating_threshold"] if threshold is None else threshold
    assert got["threshold_used"] == used
    flagged = world.models[variant].score(world.history, rows).astype(np.float64) >= used
    assert got["confusion"] == {
        "true_positives": (flagged & fraud).sum(),
        "false_positives": (flagged & ~fraud).sum(),
        "false_negatives": (~flagged & fraud).sum(),
        "true_negatives": (~flagged & ~fraud).sum(),
    }
    recalls = [p["recall"] for p in got["pr_curve"]]
    assert recalls == sorted(recalls) and recalls[-1] == 1


def test_metrics_default_to_engineered_and_compare_both(client):
    got = client.get("/models/lstm/metrics").json()
    assert got["feature_set"] == "engineered"
    comparison = got["raw_vs_engineered"]
    raw = client.get("/models/lstm/metrics", params={"feature_set": "raw"}).json()
    assert comparison["engineered"]["pr_auc"] == got["pr_auc"]
    assert comparison["raw"]["pr_auc"] == raw["pr_auc"]
    assert comparison["pr_auc_change"] == pytest.approx(got["pr_auc"] - raw["pr_auc"])


@pytest.mark.parametrize("view", ["headline", "all"])
def test_compare_is_every_model_raw_and_engineered(client, view):
    got = client.get("/compare", params={"view": view}).json()
    assert got["view"] == view
    assert [r["model"] for r in got["rows"]] == list(MODEL_NAMES)
    models = {m["name"]: m for m in client.get("/models").json()}
    for row in got["rows"]:
        for feature_set in FEATURE_SETS:
            assert row[feature_set] == models[row["model"]]["variants"][feature_set]["metrics"][view]
        assert row["pr_auc_change"] == pytest.approx(row["engineered"]["pr_auc"] - row["raw"]["pr_auc"])


def test_unknown_model_is_404(client):
    assert client.get("/models/oracle/metrics").status_code == 404
    assert client.post("/predict/oracle", json=body()).status_code == 404


@pytest.mark.parametrize(
    "query",
    ["threshold=2.0", "threshold=-0.1", "threshold=nan", "threshold=x", "view=x", "feature_set=cooked"],
)
def test_bad_metric_queries_are_422(client, query):
    assert client.get(f"/models/xgboost/metrics?{query}").status_code == 422


def test_bad_compare_view_is_422(client):
    assert client.get("/compare?view=some").status_code == 422


def test_bad_feature_set_on_predict_is_422(client, loaded):
    assert client.post("/predict/xgboost?feature_set=cooked", json=body()).status_code == 422
    assert count(loaded, scored_transactions) == 0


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


def test_untrained_variant_is_listed_but_503(loaded, world, tmp_path):
    for name in ("logistic-regression", "xgboost"):
        shutil.copytree(world.artifacts / name, tmp_path / name)
    shutil.copytree(world.artifacts / "lstm" / "raw", tmp_path / "lstm" / "raw")
    with TestClient(create_app(loaded, tmp_path)) as client:
        lstm = client.get("/models").json()[2]
        assert lstm["variants"]["raw"]["status"] == "trained"
        assert lstm["variants"]["engineered"]["status"] == "untrained"
        assert client.get("/models/lstm/metrics").status_code == 503
        assert client.get("/models/lstm/metrics?feature_set=raw").status_code == 200
        assert client.post("/predict/lstm", json=body()).status_code == 503
        assert client.post("/predict/lstm-focal?feature_set=raw", json=body()).status_code == 503
        row = client.get("/compare").json()["rows"][2]
        assert row["engineered"] is None and row["pr_auc_change"] is None


def test_without_features_engineered_variants_are_503_and_raw_ones_work(transactions_only, world):
    with TestClient(create_app(transactions_only, world.artifacts)) as client:
        assert client.get("/health").json()["features"] == "missing"
        answer = client.post("/predict/xgboost", json=body())
        assert answer.status_code == 503 and "loader" in answer.json()["detail"]
        assert count(transactions_only, scored_transactions) == 0  # all or nothing
        assert client.post("/predict/xgboost?feature_set=raw", json=body()).status_code == 200


def test_features_from_other_feature_code_are_refused(client, loaded):
    with loaded.begin() as connection:
        connection.execute(update(feature_meta).values(feature_version="000000000000"))
    assert client.get("/health").json()["features"] == "stale"
    answer = client.post("/predict/lstm", json=body())
    assert answer.status_code == 503 and FEATURE_VERSION in answer.json()["detail"]
    assert client.post("/predict/lstm?feature_set=raw", json=body()).status_code == 200


@pytest.mark.parametrize("feature_set", FEATURE_SETS)
def test_first_transaction_becomes_history(client, feature_set):
    url = f"/predict/lstm?feature_set={feature_set}"
    first = client.post(url, json=body()).json()
    assert first["is_first_transaction"] and first["history_length"] == 0
    second = client.post(url, json=body(timestamp="2020-03-01T12:05:00")).json()
    assert not second["is_first_transaction"] and second["history_length"] == 1
    assert second["score"] != first["score"]


def test_transactions_after_the_one_scored_are_not_history(client):
    client.post("/predict/lstm", json=body())
    earlier = client.post("/predict/lstm", json=body(timestamp="2020-02-29T12:00:00")).json()
    assert earlier["is_first_transaction"]


def stored_features(engine, transaction_id) -> np.ndarray:
    s = scored_transactions
    with engine.connect() as connection:
        row = connection.execute(
            select(*(s.c[c] for c in ENGINEERED_COLUMNS)).where(
                s.c.transaction_id == UUID(str(transaction_id))
            )
        ).one()
    return np.asarray(row, dtype=np.float32)


def test_scored_transactions_get_features_from_what_came_before(client, loaded):
    first = client.post("/predict/xgboost", json=body(amount=10.0)).json()
    later = client.post("/predict/xgboost", json=body(amount=30.0, timestamp="2020-03-01T12:30:00")).json()
    column = {c: i for i, c in enumerate(ENGINEERED_COLUMNS)}
    before, after = (
        stored_features(loaded, first["transaction_id"]),
        stored_features(loaded, later["transaction_id"]),
    )
    assert before[column["count_1h"]] == 0
    assert after[column["count_1h"]] == 1 and after[column["sum_1h"]] == pytest.approx(10.0)


def test_one_transaction_through_every_variant(client, loaded):
    request = body(transaction_id=str(uuid4()))
    for name, feature_set in VARIANTS:
        answer = client.post(f"/predict/{name}?feature_set={feature_set}", json=request).json()
        assert answer["feature_set"] == feature_set
        assert answer["is_first_transaction"]
        assert answer["is_flagged"] == (answer["score"] >= answer["threshold"])
        assert 0 <= answer["fraud_probability"] <= 1
        if name != "lstm-focal":  # undoing a loss weight can only lower a score; calibration need not
            assert answer["fraud_probability"] <= answer["score"]
    assert count(loaded, scored_transactions) == 1
    assert count(loaded, predictions) == len(VARIANTS)


@pytest.mark.parametrize("feature_set", FEATURE_SETS)
def test_scoring_again_later_gives_the_same_answer(client, loaded, feature_set):
    url = f"/predict/lstm?feature_set={feature_set}"
    request = body(transaction_id=str(uuid4()))
    before = client.post(url, json=request).json()
    features = stored_features(loaded, before["transaction_id"])
    client.post(
        url, json=body(amount=900, timestamp="2020-03-01T11:59:00")
    )  # saved later, but earlier in time
    assert client.post(url, json=request).json() == before
    assert np.array_equal(stored_features(loaded, before["transaction_id"]), features)


def test_reusing_an_id_for_another_transaction_is_409(client, loaded):
    request = body(transaction_id=str(uuid4()))
    client.post("/predict/xgboost", json=request)
    assert client.post("/predict/xgboost", json=request | {"amount": 43}).status_code == 409
    assert count(loaded, predictions) == 1


def test_benchmark_rows_never_change(client, loaded, world):
    client.post("/predict/xgboost", json=body(card=0))
    assert count(loaded, transactions) == world.table.num_rows


def repost(loaded, world, card: int, position: int) -> tuple[int, dict]:
    """Delete the card's rows from its `position`-th on, and return that row as a request."""
    row = int(np.flatnonzero(world.history.encoded.card == card)[position])
    with loaded.begin() as connection:
        connection.execute(
            delete(transactions).where(transactions.c.card == card, transactions.c.row_id >= row)
        )
    original = world.table.slice(row, 1).to_pylist()[0]
    return row, {c: original[c] for c in SCHEMA.names} | {
        "timestamp": original["timestamp"].isoformat(),
        "merchant_id": str(original["merchant_id"]),
    }


@pytest.mark.parametrize("variant", VARIANTS, ids=ids)
@pytest.mark.parametrize("position", [0, 1, 60, WINDOW - 1, WINDOW, 199])
def test_predict_matches_training(client, loaded, world, variant, position):
    """/predict on a card's n-th transaction gives what the offline pipeline gives for that row.

    Position 199 has far more than 30 days of history, so its features come from a lookback window.
    """
    name, feature_set = variant
    row, request = repost(loaded, world, 30, position)
    answer = client.post(f"/predict/{name}?feature_set={feature_set}", json=request).json()
    assert answer["history_length"] == min(position, WINDOW - 1)
    assert answer["score"] == pytest.approx(
        world.models[variant].score(world.history, np.array([row]))[0], abs=1e-6
    )
    np.testing.assert_allclose(
        stored_features(loaded, answer["transaction_id"]), world.features[row], rtol=1e-5, atol=1e-4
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
    table = pa.Table.from_pylist([{c: r[c] for c in SCHEMA.names} for r in rows], schema=SCHEMA)
    served = CardHistory(world.encoder.encode(table))
    online = served.windows(np.array([len(rows) - 1]))
    offline = world.history.windows(np.array([row]))
    assert np.array_equal(online.ids, offline.ids)
    assert np.array_equal(online.numeric, offline.numeric)
    # history rows carry the features the loader stored, which are the training features
    stored = np.array([[r[c] for c in ENGINEERED_COLUMNS] for r in earlier], dtype=np.float32)
    np.testing.assert_array_equal(stored, world.features[row - len(earlier) : row])
