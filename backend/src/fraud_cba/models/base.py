"""The interface every model shares, so training, evaluation and the API treat them alike."""

from pathlib import Path
from typing import Protocol, Self

import numpy as np
import numpy.typing as npt

from fraud_cba.constants import FeatureSet
from fraud_cba.data.dataset import Labels
from fraud_cba.features.encode import Encoder
from fraud_cba.features.history import CardHistory

Scores = npt.NDArray[np.float32]


class Model(Protocol):
    """Constructors take `(encoder, feature_set="raw", seed=0)`.

    A model with `feature_set == "engineered"` also reads `history.encoded.engineered`.
    """

    feature_set: FeatureSet

    def fit(self, history: CardHistory, labels: Labels) -> dict[str, object]:
        """Train on the train split, stop early on validation. Returns facts worth recording."""
        ...

    def score(self, history: CardHistory, rows: npt.NDArray[np.int64]) -> Scores:
        """Suspicion in [0, 1] for each of `rows`, from that row and the card's earlier rows only."""
        ...

    def save(self, folder: Path) -> None: ...

    @classmethod
    def load(cls, folder: Path, encoder: Encoder, feature_set: FeatureSet) -> Self: ...


def fraud_weight(labels: Labels) -> float:
    """Legit transactions per fraud in the train split."""
    fraud = labels.fraud[labels.rows("train")]
    return float((~fraud).sum() / fraud.sum())
