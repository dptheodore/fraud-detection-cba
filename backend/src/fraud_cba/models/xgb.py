"""XGBoost on the current transaction.

Ids rank values by how common they are in training, so the fields with thousands of values (merchant,
city) go in as plain numbers; the small ones are split as categories.
"""

from pathlib import Path
from typing import Self

import numpy as np
import numpy.typing as npt
import xgboost as xgb

from fraud_cba.data.dataset import Labels
from fraud_cba.evaluation.metrics import pr_auc
from fraud_cba.features.encode import FIELDS, Encoder
from fraud_cba.features.history import CardHistory
from fraud_cba.models.base import Scores, fraud_weight

ORDERED = ("merchant", "city", "hour")
FEATURES = [*FIELDS, "amount"]
TYPES = ["q" if f in (*ORDERED, "amount") else "c" for f in FEATURES]
PARAMS = {
    "objective": "binary:logistic",
    "tree_method": "hist",
    "max_depth": 8,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 50,
    "disable_default_eval_metric": 1,
}
ROUNDS = 600
PATIENCE = 40


def _headline_pr_auc(predictions: npt.NDArray[np.float32], data: xgb.DMatrix) -> tuple[str, float]:
    return "pr_auc", pr_auc(predictions, data.get_label().astype(bool))


class XGBoostModel:
    def __init__(self, encoder: Encoder, seed: int = 0):
        self.seed = seed
        self.booster = xgb.Booster()

    @staticmethod
    def _features(history: CardHistory, rows: npt.NDArray[np.int64]) -> npt.NDArray[np.float32]:
        e = history.encoded
        x = np.empty((len(rows), len(FEATURES)), np.float32)
        x[:, :-1] = e.ids[rows]
        x[:, -1] = e.amount[rows]
        return x

    def fit(self, history: CardHistory, labels: Labels) -> dict[str, object]:
        def matrix(rows: npt.NDArray[np.int64], ref: xgb.DMatrix | None = None) -> xgb.QuantileDMatrix:
            return xgb.QuantileDMatrix(
                self._features(history, rows),
                labels.fraud[rows],
                feature_names=FEATURES,
                feature_types=TYPES,
                enable_categorical=True,
                ref=ref,
            )

        train = matrix(labels.rows("train"))
        validation = labels.rows("validation")
        held_out = matrix(validation[labels.headline[validation]], ref=train)
        self.booster = xgb.train(
            {**PARAMS, "scale_pos_weight": fraud_weight(labels), "seed": self.seed},
            train,
            num_boost_round=ROUNDS,
            evals=[(held_out, "validation")],
            custom_metric=_headline_pr_auc,
            maximize=True,
            early_stopping_rounds=PATIENCE,
            verbose_eval=20,
        )
        best = self.booster.best_iteration
        self.booster = self.booster[: best + 1]
        return {"trees": best + 1}

    def score(self, history: CardHistory, rows: npt.NDArray[np.int64]) -> Scores:
        data = xgb.DMatrix(
            self._features(history, rows),
            feature_names=FEATURES,
            feature_types=TYPES,
            enable_categorical=True,
        )
        return self.booster.predict(data)

    def save(self, folder: Path) -> None:
        self.booster.save_model(folder / "weights.ubj")

    @classmethod
    def load(cls, folder: Path, encoder: Encoder) -> Self:
        model = cls(encoder)
        model.booster.load_model(folder / "weights.ubj")
        return model
