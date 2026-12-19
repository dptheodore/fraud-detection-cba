"""Serves metrics at any threshold from the table evaluation wrote."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow.compute as pc
import pyarrow.parquet as pq

from fraud_cba.api.schemas import Confusion, CurvePoint, FeatureComparison, ModelMetrics, Topline
from fraud_cba.constants import VIEWS, FeatureSet, ModelName, View

PLOT_POINTS = 400


class Evaluation:
    def __init__(self, name: ModelName, feature_set: FeatureSet, folder: Path):
        self.name: ModelName = name
        self.feature_set: FeatureSet = feature_set
        metrics: dict[str, Any] = json.loads((folder / "metrics.json").read_text())
        self.threshold: float = metrics["threshold"]
        self.target_recall: float = metrics["target_recall"]
        self.topline: dict[View, Topline] = {v: Topline(**metrics["test"][v]) for v in VIEWS}
        table = pq.read_table(folder / "curve.parquet")
        self._curves: dict[View, dict[str, npt.NDArray[Any]]] = {}
        self._plots: dict[View, list[CurvePoint]] = {}
        for view in VIEWS:
            rows = table.filter(pc.equal(table["view"], view))  # pyright: ignore[reportAttributeAccessIssue]
            self._curves[view] = {c: rows[c].to_numpy() for c in ("threshold", "tp", "fp", "fn", "tn")}
            self._plots[view] = self._plot(self._curves[view])

    @staticmethod
    def _plot(curve: dict[str, npt.NDArray[Any]]) -> list[CurvePoint]:
        """The curve in order of rising recall, thinned to one point per step of recall."""
        flagged = curve["tp"] + curve["fp"]
        keep = np.flatnonzero(flagged > 0)[::-1]
        recall = curve["tp"][keep] / (curve["tp"] + curve["fn"])[keep]
        step = np.floor(recall * PLOT_POINTS)
        keep = keep[np.r_[True, step[1:] != step[:-1]]]
        return [
            CurvePoint(
                threshold=float(curve["threshold"][i]),
                precision=float(curve["tp"][i] / flagged[i]),
                recall=float(curve["tp"][i] / (curve["tp"][i] + curve["fn"][i])),
            )
            for i in keep
        ]

    def at(self, threshold: float | None, view: View, comparison: FeatureComparison) -> ModelMetrics:
        curve = self._curves[view]
        wanted = self.threshold if threshold is None else threshold
        i = int(np.abs(curve["threshold"] - wanted).argmin())
        tp, fp, fn, tn = (int(curve[c][i]) for c in ("tp", "fp", "fn", "tn"))
        topline = self.topline[view]
        return ModelMetrics(
            name=self.name,
            feature_set=self.feature_set,
            view=view,
            operating_threshold=self.threshold,
            threshold_used=float(curve["threshold"][i]),
            pr_auc=topline.pr_auc,
            fraud_rate=topline.frauds / topline.transactions,
            precision=tp / (tp + fp) if tp + fp else None,
            recall=tp / (tp + fn),
            confusion=Confusion(true_positives=tp, false_positives=fp, false_negatives=fn, true_negatives=tn),
            pr_curve=self._plots[view],
            raw_vs_engineered=comparison,
        )
