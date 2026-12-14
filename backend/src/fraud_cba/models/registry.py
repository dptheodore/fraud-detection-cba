"""Which models exist, and which of them have been trained."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fraud_cba.constants import ModelName
from fraud_cba.features.encode import Encoder
from fraud_cba.models.base import Model
from fraud_cba.models.logreg import LogisticRegressionModel
from fraud_cba.models.lstm import LSTMModel
from fraud_cba.models.xgb import XGBoostModel

MODEL_CLASSES: dict[ModelName, type[LogisticRegressionModel] | type[XGBoostModel] | type[LSTMModel]] = {
    "logistic-regression": LogisticRegressionModel,
    "xgboost": XGBoostModel,
    "lstm": LSTMModel,
}


@dataclass(frozen=True)
class Trained:
    model: Model
    encoder: Encoder
    metadata: dict[str, Any]

    @property
    def version(self) -> str:
        return self.metadata["version"]


def is_trained(folder: Path) -> bool:
    return (folder / "metadata.json").exists()


def weights_version(folder: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted([*folder.glob("weights.*"), folder / "encoder.json"]):
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def load_trained(name: ModelName, artifacts: Path) -> Trained:
    folder = artifacts / name
    encoder = Encoder.load(folder / "encoder.json")
    metadata = json.loads((folder / "metadata.json").read_text())
    return Trained(MODEL_CLASSES[name].load(folder, encoder), encoder, metadata)
