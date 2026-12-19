import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pytest

from fraud_cba.constants import VARIANTS, Variant
from fraud_cba.data.dataset import Labels, labels_from
from fraud_cba.evaluation.evaluate import evaluate
from fraud_cba.features.encode import Encoder
from fraud_cba.features.engineered import FEATURE_VERSION, FeatureScaler, from_table
from fraud_cba.features.history import CardHistory
from fraud_cba.models import logreg, lstm, xgb
from fraud_cba.models.base import Model, fraud_weight
from fraud_cba.models.registry import MODEL_CLASSES, variant_folder, weights_version
from tests.synthetic import dataset


@dataclass(frozen=True)
class World:
    table: pa.Table
    encoder: Encoder
    scaler: FeatureScaler
    features: npt.NDArray[np.float32]  # unscaled engineered features of every row
    history: CardHistory  # with scaled engineered features, so every variant can read it
    labels: Labels
    artifacts: Path
    models: dict[Variant, Model]

    def encode(self, table: pa.Table) -> CardHistory:
        """A history of other rows, encoded the way `history` was."""
        encoded = self.encoder.encode(table)
        engineered = self.scaler.transform(from_table(table))
        return CardHistory(dataclasses.replace(encoded, engineered=engineered))


@pytest.fixture(scope="session")
def world(tmp_path_factory: pytest.TempPathFactory) -> World:
    """Every variant trained for a moment on the synthetic dataset, with its artifacts written."""
    table = dataset()
    labels = labels_from(table)
    encoder = Encoder.fit(table, labels.split == 0)
    features = from_table(table)
    scaler = FeatureScaler.fit(features, labels.split == 0)
    encoded = dataclasses.replace(encoder.encode(table), engineered=scaler.transform(features))
    history = CardHistory(encoded)
    root = tmp_path_factory.mktemp("world")
    models: dict[Variant, Model] = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lstm, "MAX_EPOCHS", 2)
        patch.setattr(logreg, "MAX_EPOCHS", 2)
        patch.setattr(xgb, "ROUNDS", 10)
        for name, feature_set in VARIANTS:
            model = MODEL_CLASSES[name](encoder, feature_set)
            model.fit(history, labels)
            folder = variant_folder(root / "artifacts", name, feature_set)
            folder.mkdir(parents=True)
            encoder.save(folder / "encoder.json")
            if feature_set == "engineered":
                scaler.save(folder / "features.json")
            model.save(folder)
            evaluate(model, history, labels, folder, root / "scores" / name / feature_set)
            weight = fraud_weight(labels)
            focal = name == "lstm-focal"
            metadata = {
                "name": name,
                "feature_set": feature_set,
                "version": weights_version(folder),
                "fraud_weight": weight,
                "probability": {"method": "platt", "a": 1.0, "b": -2.0}
                if focal
                else {"method": "prior-correction", "weight": weight},
                "feature_version": FEATURE_VERSION if feature_set == "engineered" else None,
                "training": {"gamma": lstm.GAMMA, "alpha": lstm.ALPHA} if focal else {},
            }
            (folder / "metadata.json").write_text(json.dumps(metadata))
            models[(name, feature_set)] = model
    return World(table, encoder, scaler, features, history, labels, root / "artifacts", models)
