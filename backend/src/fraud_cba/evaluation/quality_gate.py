"""Fail if a committed model variant has become worse than its minimum.

python -m fraud_cba.evaluation.quality_gate

Scores the validation split with the weights in artifacts/, so it catches broken weights and changed
feature code, not just bad numbers in a file. Variants without artifacts are skipped.
artifacts/minimums.json holds {model: {feature set: minimum validation headline PR-AUC}}.
"""

import json
import sys

from fraud_cba.config import settings
from fraud_cba.constants import VARIANTS, Variant
from fraud_cba.data.dataset import load, with_engineered
from fraud_cba.evaluation.metrics import pr_auc
from fraud_cba.features.engineered import FEATURE_VERSION
from fraud_cba.features.history import CardHistory
from fraud_cba.models.lstm import LSTMModel
from fraud_cba.models.registry import Trained, is_trained, load_trained, variant_folder, weights_version


def main() -> int:
    artifacts = settings.artifacts_dir
    minimums: dict[str, dict[str, float]] = json.loads((artifacts / "minimums.json").read_text())
    variants: list[Variant] = [v for v in VARIANTS if is_trained(variant_folder(artifacts, *v))]
    if not variants:
        print("no trained models to check")
        return 1
    failed = False
    models: dict[Variant, Trained] = {v: load_trained(*v, artifacts) for v in variants}
    # Every variant is trained on the same rows, so encoders, and the scalers of engineered variants,
    # are identical unless one is stale.
    encoder = models[variants[0]].encoder
    scalers = [t.scaler for t in models.values() if t.scaler is not None]
    _, encoded, labels = load(encoder)
    if scalers:
        encoded, _ = with_engineered(encoded, labels, scalers[0])
    history = CardHistory(encoded)
    rows = labels.rows("validation")
    headline = rows[labels.headline[rows]]
    for (name, feature_set), trained in models.items():
        label = f"{name} / {feature_set}"
        problem = None
        if trained.encoder != encoder:
            problem = "its encoder differs from the others'; retrain it"
        elif trained.scaler is not None and trained.scaler != scalers[0]:
            problem = "its feature scaler differs from the others'; retrain it"
        elif trained.scaler is not None and trained.metadata.get("feature_version") != FEATURE_VERSION:
            trained_on = trained.metadata.get("feature_version")
            problem = f"it was trained on features {trained_on}, code has {FEATURE_VERSION}"
        elif trained.version != weights_version(variant_folder(artifacts, name, feature_set)):
            problem = "the weights are not the ones that were evaluated"
        if problem:
            print(f"{label}: FAIL, {problem}")
            failed = True
            continue
        value = pr_auc(trained.model.score(history, headline), labels.fraud[headline])
        if isinstance(trained.model, LSTMModel):
            trained.model.release()  # its copy of every row; four of them would not fit in a CI runner
        minimum = minimums.get(name, {}).get(feature_set)
        ok = minimum is not None and value >= minimum
        print(f"{label}: {'ok' if ok else 'FAIL'}, PR-AUC {value:.4f}, minimum {minimum or 'missing'}")
        failed |= not ok
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
