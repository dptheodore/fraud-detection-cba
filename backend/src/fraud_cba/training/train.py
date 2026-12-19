"""Train and evaluate model variants.

python -m fraud_cba.training.train {logistic-regression,xgboost,lstm,lstm-focal,all}
    [--features raw|engineered|both] [--seed 0]

Each variant is written to artifacts/<model>/<feature set>/, and its validation and test scores to
runs/<model>/<feature set>/. The data is loaded once for all the variants asked for.
"""

import argparse
import contextlib
import json
import time
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import torch

from fraud_cba.config import REPO_ROOT, settings
from fraud_cba.constants import DATASET_REVISION, FEATURE_SETS, MODEL_NAMES, FeatureSet, ModelName
from fraud_cba.data.dataset import Labels, load, with_engineered
from fraud_cba.evaluation.evaluate import evaluate, saved_scores
from fraud_cba.evaluation.metrics import fit_platt
from fraud_cba.features.encode import Encoder
from fraud_cba.features.engineered import FEATURE_VERSION, FeatureScaler
from fraud_cba.features.history import CardHistory
from fraud_cba.models.base import Model, fraud_weight
from fraud_cba.models.lstm import LSTMFocalModel, LSTMModel
from fraud_cba.models.registry import MODEL_CLASSES, variant_folder, weights_version


def probability(model: Model, labels: Labels, scores_folder: Path) -> dict[str, Any]:
    """How to turn this model's scores into fraud probabilities."""
    if isinstance(model, LSTMFocalModel):
        validation = labels.rows("validation")
        return {
            "method": "platt",
            **fit_platt(saved_scores(labels, scores_folder)["validation"], labels.fraud[validation]),
        }
    return {"method": "prior-correction", "weight": fraud_weight(labels)}


def libraries() -> dict[str, str]:
    found: dict[str, str] = {}
    for package in ("torch", "xgboost-cpu", "numpy", "polars"):
        with contextlib.suppress(PackageNotFoundError):
            found[package] = version(package)
    return found


def train_variant(
    name: ModelName,
    feature_set: FeatureSet,
    seed: int,
    encoder: Encoder,
    scaler: FeatureScaler | None,
    history: CardHistory,
    labels: Labels,
) -> dict[str, Any]:
    print(f"== {name} / {feature_set}", flush=True)
    model = MODEL_CLASSES[name](encoder, feature_set, seed=seed)
    started = time.time()
    facts = model.fit(history, labels)
    seconds = time.time() - started

    folder = variant_folder(settings.artifacts_dir, name, feature_set)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metadata.json").unlink(missing_ok=True)  # written last: it marks the variant as trained
    encoder.save(folder / "encoder.json")
    if feature_set == "engineered":
        assert scaler is not None
        scaler.save(folder / "features.json")
    else:
        (folder / "features.json").unlink(missing_ok=True)
    model.save(folder)
    scores_folder = REPO_ROOT / "runs" / name / feature_set
    result = evaluate(model, history, labels, folder, scores_folder)
    if isinstance(model, LSTMModel):
        model.release()
    metadata = {
        "name": name,
        "feature_set": feature_set,
        "version": weights_version(folder),
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "training_seconds": round(seconds),
        "device": "cuda" if isinstance(model, LSTMModel) and model.device.type == "cuda" else "cpu",
        "seed": seed,
        "fraud_weight": fraud_weight(labels),
        "probability": probability(model, labels, scores_folder),
        "feature_version": FEATURE_VERSION if feature_set == "engineered" else None,
        "dataset_revision": DATASET_REVISION,
        "libraries": libraries(),
        "training": facts,
    }
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=1) + "\n")
    print(json.dumps(result["test"], indent=1), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", choices=[*MODEL_NAMES, "all"])
    parser.add_argument("--features", choices=[*FEATURE_SETS, "both"], default="both")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    names: list[ModelName] = list(MODEL_NAMES) if args.model == "all" else [args.model]
    feature_sets: list[FeatureSet] = list(FEATURE_SETS) if args.features == "both" else [args.features]
    if torch.cuda.is_available():
        print(f"LSTMs train on {torch.cuda.get_device_name()}", flush=True)

    encoder, encoded, labels = load()
    scaler = None
    if "engineered" in feature_sets:
        encoded, scaler = with_engineered(encoded, labels)
    history = CardHistory(encoded)
    for name in names:
        for feature_set in feature_sets:
            train_variant(name, feature_set, args.seed, encoder, scaler, history, labels)


if __name__ == "__main__":
    main()
