"""LSTM over a card's recent transactions, with a fraud logit at every step."""

import copy
import time
from pathlib import Path
from typing import Self

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor, nn

from fraud_cba.constants import WINDOW
from fraud_cba.data.dataset import Labels
from fraud_cba.evaluation.metrics import pr_auc
from fraud_cba.features.encode import FIELDS, Encoder
from fraud_cba.features.history import NUMERIC, CardHistory, Windows
from fraud_cba.models.base import Scores, fraud_weight

EMBEDDING = {"chip": 4, "mcc": 16, "merchant": 16, "city": 16, "state": 8, "errors": 8, "hour": 4, "dow": 4}
HIDDEN = 128
BATCH = 256
LEARNING_RATE = 4e-3
MAX_EPOCHS = 8
PATIENCE = 2


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Network(nn.Module):
    def __init__(self, sizes: dict[str, int], hidden: int = HIDDEN):
        super().__init__()
        self.embeddings = nn.ModuleList(nn.Embedding(sizes[f], EMBEDDING[f], padding_idx=0) for f in FIELDS)
        self.lstm = nn.LSTM(sum(EMBEDDING.values()) + len(NUMERIC), hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def hidden(self, ids: Tensor, numeric: Tensor) -> Tensor:
        parts = [embedding(ids[..., j]) for j, embedding in enumerate(self.embeddings)]
        return self.lstm(torch.cat([*parts, numeric], dim=-1))[0]

    def forward(self, ids: Tensor, numeric: Tensor) -> Tensor:
        """A logit per step. Padding is on the right, so it cannot reach a real step."""
        return self.head(self.hidden(ids, numeric)).squeeze(-1)

    def last(self, ids: Tensor, numeric: Tensor, length: Tensor) -> Tensor:
        """The logit of each window's last real step."""
        h = self.hidden(ids, numeric)
        return self.head(h[torch.arange(len(h), device=h.device), length - 1]).squeeze(-1)


def supervised_steps(windows: Windows, fresh: npt.NDArray[np.int64]) -> npt.NDArray[np.bool_]:
    """The last `fresh` real steps of each window: those no earlier window has trained on."""
    steps = np.arange(windows.rows.shape[1])
    end = windows.length[:, None]
    return (steps < end) & (steps >= end - fresh[:, None])


class LSTMModel:
    def __init__(self, encoder: Encoder, seed: int = 0):
        torch.manual_seed(seed)
        self.seed = seed
        self.sizes = encoder.sizes
        self.device = device()
        self.network = Network(self.sizes).to(self.device)

    def _inputs(self, windows: Windows) -> tuple[Tensor, Tensor]:
        ids = torch.from_numpy(windows.ids).to(self.device)
        return ids, torch.from_numpy(windows.numeric).to(self.device)

    def train_step(
        self,
        optimizer: torch.optim.Optimizer,
        windows: Windows,
        fresh: npt.NDArray[np.int64],
        fraud: npt.NDArray[np.bool_],
        weight: float,
    ) -> float:
        self.network.train()
        mask = supervised_steps(windows, fresh)
        target = torch.from_numpy(fraud[windows.rows[mask]].astype(np.float32)).to(self.device)
        logits = self.network(*self._inputs(windows))[torch.from_numpy(mask).to(self.device)]
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits, target, pos_weight=torch.tensor(weight, device=self.device)
        )
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
        optimizer.step()
        return loss.item()

    def fit(self, history: CardHistory, labels: Labels) -> dict[str, object]:
        weight = fraud_weight(labels)
        ends, fresh = history.training_ends(labels.split == 0)
        validation = labels.rows("validation")
        headline = labels.headline[validation]
        rng = np.random.default_rng(self.seed)
        steps = MAX_EPOCHS * -(-len(ends) // BATCH)
        optimizer = torch.optim.Adam(self.network.parameters(), lr=LEARNING_RATE)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, LEARNING_RATE, steps, pct_start=0.05)
        best, best_epoch, best_state = -1.0, 0, copy.deepcopy(self.network.state_dict())
        log: list[dict[str, float]] = []
        for epoch in range(1, MAX_EPOCHS + 1):
            started = time.time()
            losses: list[float] = []
            order = rng.permutation(len(ends))
            for i in range(0, len(order), BATCH):
                pick = order[i : i + BATCH]
                losses.append(
                    self.train_step(optimizer, history.windows(ends[pick]), fresh[pick], labels.fraud, weight)
                )
                schedule.step()
            scores = self.score(history, validation)
            value = pr_auc(scores[headline], labels.fraud[validation][headline])
            log.append({"epoch": epoch, "loss": float(np.mean(losses)), "validation_pr_auc": value})
            print(f"{log[-1]} ({time.time() - started:.0f}s)", flush=True)
            if value > best:
                best, best_epoch = value, epoch
                best_state = copy.deepcopy(self.network.state_dict())
            elif epoch - best_epoch >= PATIENCE:
                break
        self.network.load_state_dict(best_state)
        return {"best_epoch": best_epoch, "log": log}

    @torch.inference_mode()
    def score(self, history: CardHistory, rows: npt.NDArray[np.int64], batch: int = 1024) -> Scores:
        self.network.eval()
        out = np.empty(len(rows), np.float32)
        for i in range(0, len(rows), batch):
            windows = history.windows(rows[i : i + batch], WINDOW)
            length = torch.from_numpy(windows.length).to(self.device)
            logits = self.network.last(*self._inputs(windows), length)
            out[i : i + batch] = torch.sigmoid(logits).cpu().numpy()
        return out

    def save(self, folder: Path) -> None:
        torch.save(self.network.state_dict(), folder / "weights.pt")

    @classmethod
    def load(cls, folder: Path, encoder: Encoder) -> Self:
        model = cls(encoder)
        state = torch.load(folder / "weights.pt", map_location=model.device, weights_only=True)
        model.network.load_state_dict(state)
        return model
