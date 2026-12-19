"""LSTM over a card's recent transactions, with a fraud logit at every step.

The encoded rows are copied to the model's device once, and windows are gathered there, so a GPU is
not left waiting on numpy. Which rows a window holds is decided by `CardHistory.window_rows` alone.
"""

import copy
import time
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Self

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor, nn

from fraud_cba.constants import WINDOW, FeatureSet
from fraud_cba.data.dataset import Labels
from fraud_cba.evaluation.metrics import pr_auc
from fraud_cba.features.encode import FIELDS, Encoder
from fraud_cba.features.engineered import ENGINEERED_COLUMNS
from fraud_cba.features.history import NUMERIC, CardHistory
from fraud_cba.models.base import Scores, fraud_weight
from fraud_cba.models.losses import focal_loss, weighted_bce

EMBEDDING = {"chip": 4, "mcc": 16, "merchant": 16, "city": 16, "state": 8, "errors": 8, "hour": 4, "dow": 4}
HIDDEN = 128
MAX_EPOCHS = 8
PATIENCE = 2
CURVE_POINTS = 20  # training-loss points recorded per epoch
# (windows per batch, peak learning rate) per device type. V1's CPU settings on the GPU too: batches of
# 1024 trained four times faster, but stopped early and lost about 0.04 test PR-AUC.
SCHEDULE = {"cpu": (256, 4e-3), "cuda": (256, 4e-3)}
SCORE_BATCH = {"cpu": 1024, "cuda": 8192}


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Network(nn.Module):
    def __init__(self, sizes: dict[str, int], numeric: int = len(NUMERIC), hidden: int = HIDDEN):
        super().__init__()
        self.embeddings = nn.ModuleList(nn.Embedding(sizes[f], EMBEDDING[f], padding_idx=0) for f in FIELDS)
        self.lstm = nn.LSTM(sum(EMBEDDING.values()) + numeric, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def hidden(self, ids: Tensor, numeric: Tensor) -> Tensor:
        parts = [embedding(ids[..., j]) for j, embedding in enumerate(self.embeddings)]
        return self.lstm(torch.cat([*parts, numeric.to(parts[0].dtype)], dim=-1))[0]

    def forward(self, ids: Tensor, numeric: Tensor) -> Tensor:
        """A logit per step. Padding is on the right, so it cannot reach a real step."""
        return self.head(self.hidden(ids, numeric)).squeeze(-1)

    def last(self, ids: Tensor, numeric: Tensor, length: Tensor) -> Tensor:
        """The logit of each window's last real step."""
        h = self.hidden(ids, numeric)
        return self.head(h[torch.arange(len(h), device=h.device), length - 1]).squeeze(-1)


def supervised_steps(
    rows: npt.NDArray[np.int64], length: npt.NDArray[np.int64], fresh: npt.NDArray[np.int64]
) -> npt.NDArray[np.bool_]:
    """The last `fresh` real steps of each window: those no earlier window has trained on."""
    steps = np.arange(rows.shape[1])
    end = length[:, None]
    return (steps < end) & (steps >= end - fresh[:, None])


class OnDevice:
    """A history's encoded rows as tensors on one device."""

    def __init__(self, history: CardHistory, engineered: bool, where: torch.device):
        self.history = history
        self.device = where
        self.ids = torch.from_numpy(history.encoded.ids.astype(np.int32)).to(where)
        self.numeric = torch.from_numpy(history.step_features(engineered)).to(where)

    def gather(self, rows: npt.NDArray[np.int64]) -> tuple[Tensor, Tensor]:
        """ids and numbers of the steps in `rows` ([B, L], -1 = padding); padding is all zeros."""
        index = torch.from_numpy(rows).to(self.device, non_blocking=True)
        real = (index >= 0).unsqueeze(-1)
        index = index.clamp(min=0)
        return self.ids[index] * real, self.numeric[index] * real


class LSTMModel:
    schedule = SCHEDULE

    def __init__(self, encoder: Encoder, feature_set: FeatureSet = "raw", seed: int = 0):
        torch.manual_seed(seed)
        self.seed = seed
        self.feature_set: FeatureSet = feature_set
        self.sizes = encoder.sizes
        self.device = device()
        self.batch, self.learning_rate = self.schedule[self.device.type]
        numeric = len(NUMERIC) + (len(ENGINEERED_COLUMNS) if feature_set == "engineered" else 0)
        self.network = Network(self.sizes, numeric).to(self.device)
        self._data: OnDevice | None = None

    def on_device(self, history: CardHistory) -> OnDevice:
        if self._data is None or self._data.history is not history:
            self._data = None  # free the old copy before making the new one
            self._data = OnDevice(history, self.feature_set == "engineered", self.device)
        return self._data

    def release(self) -> None:
        """Drop the on-device copy of the last history scored or trained on."""
        self._data = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _autocast(self) -> AbstractContextManager[object]:
        if self.device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    def loss(self, logits: Tensor, target: Tensor, weight: float) -> Tensor:
        return weighted_bce(logits, target, weight)

    def initialize(self, labels: Labels) -> dict[str, object]:
        """Set up the network before training, from the training labels. Returns facts to record."""
        return {}

    def validation_loss(self, scores: Scores, fraud: npt.NDArray[np.bool_], weight: float) -> float:
        """The training loss on validation rows, from their scores."""
        p = np.clip(scores.astype(np.float64), 1e-7, 1 - 1e-7)
        logits = torch.from_numpy(np.log(p / (1 - p)))
        return float(self.loss(logits, torch.from_numpy(fraud.astype(np.float64)), weight))

    def train_step(
        self,
        optimizer: torch.optim.Optimizer,
        history: CardHistory,
        ends: npt.NDArray[np.int64],
        fresh: npt.NDArray[np.int64],
        fraud: npt.NDArray[np.bool_],
        weight: float,
    ) -> float:
        self.network.train()
        rows, length = history.window_rows(ends)
        mask = supervised_steps(rows, length, fresh)
        target = torch.from_numpy(fraud[rows[mask]].astype(np.float32)).to(self.device)
        ids, numeric = self.on_device(history).gather(rows)
        with self._autocast():
            logits = self.network(ids, numeric)
        logits = logits[torch.from_numpy(mask).to(self.device)].float()
        loss = self.loss(logits, target, weight)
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
        steps = MAX_EPOCHS * -(-len(ends) // self.batch)
        optimizer = torch.optim.Adam(self.network.parameters(), lr=self.learning_rate)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, self.learning_rate, steps, pct_start=0.05)
        setup = self.initialize(labels)
        best, best_epoch, best_state = -1.0, 0, copy.deepcopy(self.network.state_dict())
        log: list[dict[str, float]] = []
        curve: list[dict[str, float]] = []  # training loss, CURVE_POINTS times an epoch
        batches = -(-len(ends) // self.batch)
        every = max(batches // CURVE_POINTS, 1)
        for epoch in range(1, MAX_EPOCHS + 1):
            started = time.time()
            losses: list[float] = []
            order = rng.permutation(len(ends))
            for b, i in enumerate(range(0, len(order), self.batch)):
                pick = order[i : i + self.batch]
                losses.append(
                    self.train_step(optimizer, history, ends[pick], fresh[pick], labels.fraud, weight)
                )
                schedule.step()
                if (b + 1) % every == 0:
                    curve.append(
                        {"epoch": epoch - 1 + (b + 1) / batches, "loss": float(np.mean(losses[-every:]))}
                    )
            scores = self.score(history, validation)
            value = pr_auc(scores[headline], labels.fraud[validation][headline])
            log.append(
                {
                    "epoch": epoch,
                    "loss": float(np.mean(losses)),
                    "validation_loss": self.validation_loss(
                        scores[headline], labels.fraud[validation][headline], weight
                    ),
                    "validation_pr_auc": value,
                }
            )
            print(f"{log[-1]} ({time.time() - started:.0f}s)", flush=True)
            if value > best:
                best, best_epoch = value, epoch
                best_state = copy.deepcopy(self.network.state_dict())
            elif epoch - best_epoch >= PATIENCE:
                break
        self.network.load_state_dict(best_state)
        return {
            "best_epoch": best_epoch,
            "log": log,
            "curve": curve,
            "batch": self.batch,
            "learning_rate": self.learning_rate,
            **setup,
        }

    @torch.inference_mode()
    def score(self, history: CardHistory, rows: npt.NDArray[np.int64], batch: int | None = None) -> Scores:
        """Scored in float32, so a GPU and a CPU agree to rounding."""
        self.network.eval()
        batch = batch or SCORE_BATCH[self.device.type]
        data = self.on_device(history)
        out = np.empty(len(rows), np.float32)
        for i in range(0, len(rows), batch):
            window, length = history.window_rows(rows[i : i + batch], WINDOW)
            logits = self.network.last(*data.gather(window), torch.from_numpy(length).to(self.device))
            out[i : i + batch] = torch.sigmoid(logits).cpu().numpy()
        return out

    def save(self, folder: Path) -> None:
        torch.save(self.network.state_dict(), folder / "weights.pt")

    @classmethod
    def load(cls, folder: Path, encoder: Encoder, feature_set: FeatureSet = "raw") -> Self:
        model = cls(encoder, feature_set)
        state = torch.load(folder / "weights.pt", map_location=model.device, weights_only=True)
        model.network.load_state_dict(state)
        return model


# Focal loss settings, from the pilot (training/lstm_pilot.py, runs/lstm-focal-engineered-pilot.json).
# alpha None would mean w / (1 + w), where w is legit per fraud in the train split: the balance the
# other models' weighted cross-entropy uses. Together with the focal term that weighs legit rows by
# about 0.004, and training collapsed (validation PR-AUC under 0.01). Unweighted alpha lets the focal
# term deal with the imbalance on its own. Batch and learning rate are the weighted LSTM's, so the
# loss is the only difference between the two.
GAMMA = 2.0
ALPHA: float | None = 0.5
# Whether to start the output bias at the fraud rate's log-odds instead of 0, as Lin et al. do for focal
# loss. Off: in a sweep (runs/focal-sweep.json, bias_init "prior") it collapsed validation PR-AUC to
# 0.01-0.07 for every alpha. Legit rows start near p = 0.004, where gamma 2 leaves them almost no
# gradient, and training loss went flat within a tenth of an epoch.
PRIOR_INIT = False


class LSTMFocalModel(LSTMModel):
    """The same network, trained with focal loss instead of weighted cross-entropy."""

    def __init__(self, encoder: Encoder, feature_set: FeatureSet = "raw", seed: int = 0):
        super().__init__(encoder, feature_set, seed)
        self.gamma = GAMMA
        self.alpha = ALPHA
        self.prior_init = PRIOR_INIT

    def initialize(self, labels: Labels) -> dict[str, object]:
        if not self.prior_init:
            return {"bias_init": "zero"}
        prior = float(labels.fraud[labels.rows("train")].mean())
        with torch.no_grad():
            self.network.head.bias.fill_(float(np.log(prior / (1 - prior))))
        return {"bias_init": "prior", "prior": prior}

    def pos_weight(self, weight: float) -> float:
        """How many times a fraud counts: alpha / (1 - alpha), or exactly `weight` for alpha None."""
        return weight if self.alpha is None else self.alpha / (1 - self.alpha)

    def loss(self, logits: Tensor, target: Tensor, weight: float) -> Tensor:
        return focal_loss(logits, target, self.gamma, self.pos_weight(weight))

    def fit(self, history: CardHistory, labels: Labels) -> dict[str, object]:
        facts = super().fit(history, labels)
        weight = fraud_weight(labels)
        alpha = self.alpha if self.alpha is not None else weight / (1 + weight)
        return {
            **facts,
            "gamma": self.gamma,
            "alpha": alpha,
            "pos_weight": self.pos_weight(weight),
            "loss_form": "weighted",
        }
