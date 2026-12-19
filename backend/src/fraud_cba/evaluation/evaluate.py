"""Pick the threshold on validation, measure on test, and write what the API serves.

python -m fraud_cba.evaluation.evaluate

rebuilds metrics.json and curve.parquet of every trained variant from the scores its training run left
in runs/<model>/<feature set>/, without scoring or training anything again.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq

from fraud_cba.config import REPO_ROOT, settings
from fraud_cba.constants import TARGET_RECALL, VARIANTS, VIEWS
from fraud_cba.data.dataset import Labels, load
from fraud_cba.evaluation.metrics import (
    as_table,
    pr_auc,
    recall_at_ratio,
    threshold_at_recall,
    threshold_grid,
    threshold_table,
)
from fraud_cba.features.history import CardHistory
from fraud_cba.models.base import Model


def in_view(labels: Labels, rows: npt.NDArray[np.int64], view: str) -> npt.NDArray[np.bool_]:
    return labels.headline[rows] if view == "headline" else np.ones(len(rows), bool)


def evaluate(
    model: Model, history: CardHistory, labels: Labels, folder: Path, scores_folder: Path
) -> dict[str, Any]:
    """Score validation and test, save the scores to `scores_folder`, and summarize them in `folder`.

    The score files have the two columns Toloka's evaluate.py reads.
    """
    scores: dict[str, npt.NDArray[np.float32]] = {}
    scores_folder.mkdir(parents=True, exist_ok=True)
    for split in ("validation", "test"):
        rows = labels.rows(split)
        scores[split] = model.score(history, rows)
        pq.write_table(pa.table({"row_id": rows, "score": scores[split]}), scores_folder / f"{split}.parquet")
    return summarize(scores, labels, folder)


def saved_scores(labels: Labels, scores_folder: Path) -> dict[str, npt.NDArray[np.float32]]:
    scores: dict[str, npt.NDArray[np.float32]] = {}
    for split in ("validation", "test"):
        table = pq.read_table(scores_folder / f"{split}.parquet")
        if not np.array_equal(table["row_id"].to_numpy(), labels.rows(split)):
            raise ValueError(f"{scores_folder} does not hold the {split} rows")
        scores[split] = table["score"].to_numpy()
    return scores


def summarize(scores: dict[str, npt.NDArray[np.float32]], labels: Labels, folder: Path) -> dict[str, Any]:
    """Writes metrics.json and curve.parquet to `folder`."""
    rows = labels.rows("validation")
    keep = in_view(labels, rows, "headline")
    threshold = threshold_at_recall(scores["validation"][keep], labels.fraud[rows][keep], TARGET_RECALL)

    result: dict[str, Any] = {"threshold": threshold, "target_recall": TARGET_RECALL}
    curves = []
    for split in ("validation", "test"):
        rows = labels.rows(split)
        result[split] = {}
        for view in VIEWS:
            keep = in_view(labels, rows, view)
            s, y = scores[split][keep], labels.fraud[rows][keep]
            flagged = s >= threshold
            caught = int((flagged & y).sum())
            result[split][view] = {
                "pr_auc": pr_auc(s, y),
                "precision": caught / max(int(flagged.sum()), 1),
                "recall": caught / int(y.sum()),
                "fraud_caught_at_5_to_1": recall_at_ratio(s, y, 5),
                "transactions": len(y),
                "frauds": int(y.sum()),
            }
            if split == "test":
                declined, amount = labels.declined[rows][keep], labels.amount[rows][keep]
                table = threshold_table(s, y, declined, amount, threshold_grid(threshold))
                curves.append(as_table(table, view))
    pq.write_table(pa.concat_tables(curves), folder / "curve.parquet", compression="zstd")
    (folder / "metrics.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


def main() -> None:
    _, _, labels = load()
    for name, feature_set in VARIANTS:
        folder = settings.artifacts_dir / name / feature_set
        if (folder / "metadata.json").exists():
            summarize(saved_scores(labels, REPO_ROOT / "runs" / name / feature_set), labels, folder)
            print(f"{name} / {feature_set}: rebuilt")


if __name__ == "__main__":
    main()
