import json
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pytest

from fraud_cba.constants import ModelName
from fraud_cba.data.dataset import Labels, labels_from
from fraud_cba.evaluation.evaluate import evaluate
from fraud_cba.features.encode import Encoder
from fraud_cba.features.history import CardHistory
from fraud_cba.models import logreg, lstm, xgb
from fraud_cba.models.base import Model, fraud_weight
from fraud_cba.models.registry import MODEL_CLASSES, weights_version
from tests.synthetic import dataset


@dataclass(frozen=True)
class World:
    table: pa.Table
    encoder: Encoder
    history: CardHistory
    labels: Labels
    artifacts: Path
    models: dict[ModelName, Model]


@pytest.fixture(scope="session")
def world(tmp_path_factory: pytest.TempPathFactory) -> World:
    """Every model trained for a moment on the synthetic dataset, with its artifacts written."""
    table = dataset()
    labels = labels_from(table)
    encoder = Encoder.fit(table, labels.split == 0)
    history = CardHistory(encoder.encode(table))
    root = tmp_path_factory.mktemp("world")
    models: dict[ModelName, Model] = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lstm, "MAX_EPOCHS", 2)
        patch.setattr(logreg, "MAX_EPOCHS", 2)
        patch.setattr(xgb, "ROUNDS", 10)
        for name, cls in MODEL_CLASSES.items():
            model = cls(encoder)
            model.fit(history, labels)
            folder = root / "artifacts" / name
            folder.mkdir(parents=True)
            encoder.save(folder / "encoder.json")
            model.save(folder)
            evaluate(model, history, labels, folder, root / "scores" / name)
            metadata = {
                "name": name,
                "version": weights_version(folder),
                "fraud_weight": fraud_weight(labels),
            }
            (folder / "metadata.json").write_text(json.dumps(metadata))
            models[name] = model
    return World(table, encoder, history, labels, root / "artifacts", models)
