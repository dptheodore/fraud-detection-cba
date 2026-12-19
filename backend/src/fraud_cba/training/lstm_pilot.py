"""Before a full LSTM run: can it learn, does it converge, and how long would training take?

python -m fraud_cba.training.lstm_pilot [--model lstm|lstm-focal] [--features raw|engineered]
    [--cards 400] [--epochs 3] [--rates 1e-3 2e-3 4e-3] [--batch N]
    [--gammas 1 2] [--alphas balanced 0.5]      (lstm-focal only)

Every combination of rate (and, for focal loss, gamma and alpha) is trained on the same cards and
judged on the real validation split. Pilot weights are thrown away. The numbers go to
runs/<model>-<features>-pilot.json.
"""

import argparse
import itertools
import json
import time

import numpy as np
import torch

from fraud_cba.config import REPO_ROOT
from fraud_cba.constants import FEATURE_SETS
from fraud_cba.data.dataset import load, with_engineered
from fraud_cba.evaluation.metrics import pr_auc
from fraud_cba.features.history import CardHistory
from fraud_cba.models.base import fraud_weight
from fraud_cba.models.lstm import LSTMFocalModel, LSTMModel


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", choices=["lstm", "lstm-focal"], default="lstm")
    parser.add_argument("--features", choices=FEATURE_SETS, default="raw")
    parser.add_argument("--cards", type=int, default=400)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--rates", type=float, nargs="+", default=[1e-3, 2e-3, 4e-3])
    parser.add_argument("--batch", type=int, default=None, help="windows per batch; default per device")
    parser.add_argument("--gammas", type=float, nargs="+", default=[2.0])
    parser.add_argument("--alphas", nargs="+", default=["balanced"], help="'balanced' = w / (1 + w)")
    args = parser.parse_args()
    cls = LSTMFocalModel if args.model == "lstm-focal" else LSTMModel

    encoder, encoded, labels = load()
    if args.features == "engineered":
        encoded, _ = with_engineered(encoded, labels)
    history = CardHistory(encoded)
    weight = fraud_weight(labels)
    ends, fresh = history.training_ends(labels.split == 0)
    rng = np.random.default_rng(0)
    probe = cls(encoder, args.features)
    batch = args.batch or probe.batch
    report: dict[str, object] = {
        "model": args.model,
        "features": args.features,
        "device": str(probe.device),
        "batch": batch,
        "threads": torch.get_num_threads(),
        "fraud_weight": weight,
    }
    del probe

    # 1. Overfit 256 windows, half of them holding fraud.
    frauds = np.r_[0, np.cumsum(labels.fraud)]
    has_fraud = frauds[ends + 1] > frauds[ends + 1 - fresh]
    few = np.r_[
        rng.choice(np.flatnonzero(has_fraud), 128, replace=False),
        rng.choice(np.flatnonzero(~has_fraud), 128, replace=False),
    ]
    model = cls(encoder, args.features)
    optimizer = torch.optim.Adam(model.network.parameters(), lr=5e-3)
    losses = [
        model.train_step(optimizer, history, ends[few], fresh[few], labels.fraud, weight) for _ in range(300)
    ]
    report["overfit_loss"] = losses[::50] + losses[-1:]
    print("overfit", report["overfit_loss"], flush=True)
    model.release()

    # 2. Converge on whole cards, judged on the real validation split.
    cards = rng.choice(np.unique(encoded.card), args.cards, replace=False)
    sample = np.flatnonzero(np.isin(encoded.card[ends], cards))
    validation = labels.rows("validation")
    headline = labels.headline[validation]
    truth = labels.fraud[validation][headline]
    report["validation_fraud_rate"] = float(truth.mean())
    alphas = [None if a == "balanced" else float(a) for a in args.alphas]
    focal = cls is LSTMFocalModel
    rates: list[float] = args.rates
    gammas: list[float | None] = list(args.gammas) if focal else [None]
    grid = list(itertools.product(rates, gammas, alphas if focal else [None]))
    runs = []
    for rate, gamma, alpha in grid:
        model = cls(encoder, args.features)
        if isinstance(model, LSTMFocalModel):
            model.gamma, model.alpha = float(gamma or 2.0), alpha
        optimizer = torch.optim.Adam(model.network.parameters(), lr=rate)
        run: dict[str, object] = {"rate": rate, "windows": len(sample)}
        if focal:
            run |= {"gamma": gamma, "alpha": "balanced" if alpha is None else alpha}
        curve, scores = [], []
        speed = 0.0
        for _ in range(args.epochs):
            order = rng.permutation(sample)
            losses, started = [], time.time()
            for i in range(0, len(order), batch):
                pick = order[i : i + batch]
                losses.append(
                    model.train_step(optimizer, history, ends[pick], fresh[pick], labels.fraud, weight)
                )
            if model.device.type == "cuda":
                torch.cuda.synchronize()
            speed = len(order) / (time.time() - started)
            curve += [float(np.mean(part)) for part in np.array_split(losses, 4)]
            started = time.time()
            value = pr_auc(model.score(history, validation)[headline], truth)
            report["score_rows_per_second"] = len(validation) / (time.time() - started)
            scores.append(value)
        run |= {"loss": curve, "validation_pr_auc": scores, "windows_per_second": speed}
        runs.append(run)
        print(run, flush=True)
        model.release()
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
    out = REPO_ROOT / "runs" / f"{args.model}-{args.features}-pilot.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
