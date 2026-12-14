"""Logistic regression on the current transaction: one weight per category value, one for the amount."""

import copy
from pathlib import Path
from typing import Self

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor, nn

from fraud_cba.data.dataset import Labels
from fraud_cba.evaluation.metrics import pr_auc
from fraud_cba.features.encode import FIELDS, Encoder
from fraud_cba.features.history import CardHistory
from fraud_cba.models.base import Scores, fraud_weight

BATCH = 65_536
LEARNING_RATE = 1e-2
MAX_EPOCHS = 10
PATIENCE = 2


class Network(nn.Module):
    offsets: Tensor

    def __init__(self, sizes: dict[str, int]):
        super().__init__()
        widths = [sizes[f] for f in FIELDS]
        self.register_buffer("offsets", torch.tensor(np.r_[0, np.cumsum(widths)[:-1]], dtype=torch.int64))
        self.category = nn.Embedding(sum(widths), 1)
        nn.init.zeros_(self.category.weight)
        self.amount = nn.Linear(1, 1)

    def forward(self, ids: Tensor, amount: Tensor) -> Tensor:
        return self.category(ids + self.offsets).sum(dim=1).squeeze(-1) + self.amount(amount).squeeze(-1)


class LogisticRegressionModel:
    def __init__(self, encoder: Encoder, seed: int = 0):
        torch.manual_seed(seed)
        self.seed = seed
        self.network = Network(encoder.sizes)

    @staticmethod
    def _inputs(history: CardHistory, rows: npt.NDArray[np.int64]) -> tuple[Tensor, Tensor]:
        e = history.encoded
        return torch.from_numpy(e.ids[rows].astype(np.int64)), torch.from_numpy(e.amount[rows][:, None])

    def fit(self, history: CardHistory, labels: Labels) -> dict[str, object]:
        pos_weight = torch.tensor(fraud_weight(labels))
        train, validation = labels.rows("train"), labels.rows("validation")
        headline = labels.headline[validation]
        rng = np.random.default_rng(self.seed)
        optimizer = torch.optim.Adam(self.network.parameters(), lr=LEARNING_RATE)
        best, best_epoch, best_state = -1.0, 0, copy.deepcopy(self.network.state_dict())
        log: list[dict[str, float]] = []
        for epoch in range(1, MAX_EPOCHS + 1):
            order = rng.permutation(train)
            losses: list[float] = []
            for i in range(0, len(order), BATCH):
                rows = order[i : i + BATCH]
                loss = nn.functional.binary_cross_entropy_with_logits(
                    self.network(*self._inputs(history, rows)),
                    torch.from_numpy(labels.fraud[rows].astype(np.float32)),
                    pos_weight=pos_weight,
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            value = pr_auc(self.score(history, validation)[headline], labels.fraud[validation][headline])
            log.append({"epoch": epoch, "loss": float(np.mean(losses)), "validation_pr_auc": value})
            print(log[-1], flush=True)
            if value > best:
                best, best_epoch = value, epoch
                best_state = copy.deepcopy(self.network.state_dict())
            elif epoch - best_epoch >= PATIENCE:
                break
        self.network.load_state_dict(best_state)
        return {"best_epoch": best_epoch, "log": log}

    @torch.inference_mode()
    def score(self, history: CardHistory, rows: npt.NDArray[np.int64]) -> Scores:
        parts = [
            torch.sigmoid(self.network(*self._inputs(history, rows[i : i + 1_000_000]))).numpy()
            for i in range(0, len(rows), 1_000_000)
        ]
        return np.concatenate(parts)

    def save(self, folder: Path) -> None:
        torch.save(self.network.state_dict(), folder / "weights.pt")

    @classmethod
    def load(cls, folder: Path, encoder: Encoder) -> Self:
        model = cls(encoder)
        model.network.load_state_dict(torch.load(folder / "weights.pt", weights_only=True))
        return model
