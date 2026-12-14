"""Train and evaluate one model.

python -m fraud_cba.training.train {logistic-regression,xgboost,lstm}
"""

import argparse
import json
import time
from datetime import UTC, datetime
from importlib.metadata import version

from fraud_cba.config import REPO_ROOT, settings
from fraud_cba.constants import DATASET_REVISION, MODEL_NAMES
from fraud_cba.data.dataset import load
from fraud_cba.evaluation.evaluate import evaluate
from fraud_cba.features.history import CardHistory
from fraud_cba.models.base import fraud_weight
from fraud_cba.models.registry import MODEL_CLASSES, weights_version


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODEL_NAMES)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    encoder, encoded, labels = load()
    history = CardHistory(encoded)
    model = MODEL_CLASSES[args.model](encoder, seed=args.seed)
    started = time.time()
    facts = model.fit(history, labels)
    seconds = time.time() - started

    folder = settings.artifacts_dir / args.model
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metadata.json").unlink(missing_ok=True)  # written last: it marks the model as trained
    encoder.save(folder / "encoder.json")
    model.save(folder)
    result = evaluate(model, history, labels, folder, REPO_ROOT / "runs" / args.model)
    metadata = {
        "name": args.model,
        "version": weights_version(folder),
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "training_seconds": round(seconds),
        "seed": args.seed,
        "fraud_weight": fraud_weight(labels),
        "dataset_revision": DATASET_REVISION,
        "libraries": {p: version(p) for p in ("torch", "xgboost-cpu", "numpy")},
        "training": facts,
    }
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
