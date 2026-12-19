"""Which models exist, and which of their variants have been trained.

A variant's artifacts live in `artifacts/<model>/<feature set>/`.
"""

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from fraud_cba.constants import FeatureSet, ModelName
from fraud_cba.features.encode import Encoded, Encoder
from fraud_cba.features.engineered import FeatureScaler
from fraud_cba.models.base import Model
from fraud_cba.models.logreg import LogisticRegressionModel
from fraud_cba.models.lstm import LSTMFocalModel, LSTMModel
from fraud_cba.models.xgb import XGBoostModel

MODEL_CLASSES: dict[ModelName, type[LogisticRegressionModel] | type[XGBoostModel] | type[LSTMModel]] = {
    "logistic-regression": LogisticRegressionModel,
    "xgboost": XGBoostModel,
    "lstm": LSTMModel,
    "lstm-focal": LSTMFocalModel,
}


@dataclass(frozen=True)
class Trained:
    model: Model
    encoder: Encoder
    scaler: FeatureScaler | None  # engineered variants only
    metadata: dict[str, Any]

    @property
    def version(self) -> str:
        return self.metadata["version"]

    @property
    def feature_set(self) -> FeatureSet:
        return self.model.feature_set

    def attach(self, encoded: Encoded, features: npt.NDArray[np.float32] | None) -> Encoded:
        """`encoded` with this variant's scaled engineered features, if it uses them."""
        if self.scaler is None:
            return encoded
        if features is None:
            raise ValueError(f"{self.metadata['name']} needs engineered features")
        return dataclasses.replace(encoded, engineered=self.scaler.transform(features))


def variant_folder(artifacts: Path, name: ModelName, feature_set: FeatureSet) -> Path:
    return artifacts / name / feature_set


def is_trained(folder: Path) -> bool:
    return (folder / "metadata.json").exists()


def weights_version(folder: Path) -> str:
    """A hash of everything that decides a variant's scores."""
    digest = hashlib.sha256()
    files = [*folder.glob("weights.*"), folder / "encoder.json"]
    if (folder / "features.json").exists():
        files.append(folder / "features.json")
    for path in sorted(files):
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def load_trained(name: ModelName, feature_set: FeatureSet, artifacts: Path) -> Trained:
    folder = variant_folder(artifacts, name, feature_set)
    encoder = Encoder.load(folder / "encoder.json")
    scaler = FeatureScaler.load(folder / "features.json") if feature_set == "engineered" else None
    metadata = json.loads((folder / "metadata.json").read_text())
    model = MODEL_CLASSES[name].load(folder, encoder, feature_set)
    return Trained(model, encoder, scaler, metadata)
