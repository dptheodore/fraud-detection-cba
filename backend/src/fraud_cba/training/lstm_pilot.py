"""Before a full LSTM run: can it learn, does it converge, and how long would training take?

python -m fraud_cba.training.lstm_pilot [--cards 400] [--epochs 3]

Pilot weights are thrown away. The numbers go to runs/lstm-pilot.json.
"""

import argparse
import json
import time

import numpy as np
import torch

from fraud_cba.config import REPO_ROOT
from fraud_cba.data.dataset import load
from fraud_cba.evaluation.metrics import pr_auc
from fraud_cba.features.history import CardHistory
from fraud_cba.models.base import fraud_weight
from fraud_cba.models.lstm import BATCH, LSTMModel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=int, default=400)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--rates", type=float, nargs="+", default=[1e-3, 2e-3, 4e-3])
    args = parser.parse_args()
    encoder, encoded, labels = load()
    history = CardHistory(encoded)
    weight = fraud_weight(labels)
    ends, fresh = history.training_ends(labels.split == 0)
    rng = np.random.default_rng(0)
    report: dict[str, object] = {"threads": torch.get_num_threads(), "fraud_weight": weight}

    # 1. Overfit 256 windows, half of them holding fraud.
    frauds = np.r_[0, np.cumsum(labels.fraud)]
    has_fraud = frauds[ends + 1] > frauds[ends + 1 - fresh]
    few = np.r_[
        rng.choice(np.flatnonzero(has_fraud), 128, replace=False),
        rng.choice(np.flatnonzero(~has_fraud), 128, replace=False),
    ]
    model = LSTMModel(encoder)
    optimizer = torch.optim.Adam(model.network.parameters(), lr=5e-3)
    windows = history.windows(ends[few])
    losses = [model.train_step(optimizer, windows, fresh[few], labels.fraud, weight) for _ in range(300)]
    report["overfit_loss"] = losses[::50] + losses[-1:]
    print("overfit", report["overfit_loss"], flush=True)

    # 2. Converge on whole cards, judged on the real validation split.
    cards = rng.choice(np.unique(encoded.card), args.cards, replace=False)
    sample = np.flatnonzero(np.isin(encoded.card[ends], cards))
    validation = labels.rows("validation")
    headline = labels.headline[validation]
    truth = labels.fraud[validation][headline]
    report["validation_fraud_rate"] = float(truth.mean())
    runs = []
    speed = 0.0
    for rate in args.rates:
        model = LSTMModel(encoder)
        optimizer = torch.optim.Adam(model.network.parameters(), lr=rate)
        run: dict[str, object] = {"rate": rate, "windows": len(sample)}
        curve, scores = [], []
        for _ in range(args.epochs):
            order = rng.permutation(sample)
            losses, started = [], time.time()
            for i in range(0, len(order), BATCH):
                pick = order[i : i + BATCH]
                losses.append(
                    model.train_step(
                        optimizer, history.windows(ends[pick]), fresh[pick], labels.fraud, weight
                    )
                )
            speed = len(order) / (time.time() - started)
            curve += [float(np.mean(part)) for part in np.array_split(losses, 4)]
            started = time.time()
            value = pr_auc(model.score(history, validation)[headline], truth)
            report["score_rows_per_second"] = len(validation) / (time.time() - started)
            scores.append(value)
        run |= {"loss": curve, "validation_pr_auc": scores, "windows_per_second": speed}
        runs.append(run)
        print(run, flush=True)
    report["runs"] = runs

    # 3. What a full run would take.
    per_second = float(np.mean([r["windows_per_second"] for r in runs]))
    scoring = len(labels.rows("validation")) / float(report["score_rows_per_second"])  # type: ignore[arg-type]
    test = len(labels.rows("test")) / float(report["score_rows_per_second"])  # type: ignore[arg-type]
    epoch = len(ends) / per_second
    report["minutes"] = {
        "train_epoch": epoch / 60,
        "validation_scoring": scoring / 60,
        "test_scoring": test / 60,
        **{f"total_{n}_epochs": (n * (epoch + scoring) + test) / 60 for n in (3, 5, 8)},
    }
    print(json.dumps(report["minutes"], indent=1))
    out = REPO_ROOT / "runs" / "lstm-pilot.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
