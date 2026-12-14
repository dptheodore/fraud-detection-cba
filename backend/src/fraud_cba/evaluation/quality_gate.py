"""Fail if a committed model has become worse than its minimum.

python -m fraud_cba.evaluation.quality_gate

Scores the validation split with the weights in artifacts/, so it catches broken weights and changed
feature code, not just bad numbers in a file. Models without artifacts are skipped.
"""

import json
import sys

from fraud_cba.config import settings
from fraud_cba.constants import MODEL_NAMES, ModelName
from fraud_cba.data.dataset import load
from fraud_cba.evaluation.metrics import pr_auc
from fraud_cba.features.history import CardHistory
from fraud_cba.models.registry import is_trained, load_trained, weights_version


def main() -> int:
    minimums: dict[str, float] = json.loads((settings.artifacts_dir / "minimums.json").read_text())
    names: list[ModelName] = [n for n in MODEL_NAMES if is_trained(settings.artifacts_dir / n)]
    if not names:
        print("no trained models to check")
        return 1
    failed = False
    # Every model is trained on the same rows, so their encoders are identical unless one is stale.
    models = {n: load_trained(n, settings.artifacts_dir) for n in names}
    encoder = models[names[0]].encoder
    _, encoded, labels = load(encoder)
    history = CardHistory(encoded)
    rows = labels.rows("validation")
    headline = rows[labels.headline[rows]]
    for name, trained in models.items():
        if trained.encoder != encoder:
            print(f"{name}: FAIL, its encoder differs from {names[0]}'s; retrain it")
            failed = True
            continue
        if trained.version != weights_version(settings.artifacts_dir / name):
            print(f"{name}: FAIL, the weights are not the ones that were evaluated")
            failed = True
            continue
        value = pr_auc(trained.model.score(history, headline), labels.fraud[headline])
        ok = name in minimums and value >= minimums[name]
        print(
            f"{name}: {'ok' if ok else 'FAIL'}, PR-AUC {value:.4f}, minimum {minimums.get(name, 'missing')}"
        )
        failed |= not ok
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
