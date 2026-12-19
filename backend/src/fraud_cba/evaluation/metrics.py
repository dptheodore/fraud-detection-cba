"""Metrics on scores in [0, 1]. A transaction is flagged when its score is at or above the threshold."""

from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow as pa
from sklearn.metrics import average_precision_score

Floats = npt.NDArray[np.floating]
Bools = npt.NDArray[np.bool_]


def pr_auc(scores: Floats, fraud: Bools) -> float:
    """Area under the precision-recall curve, as average precision."""
    return float(average_precision_score(fraud, scores))


def threshold_at_recall(scores: Floats, fraud: Bools, target: float) -> float:
    """The highest threshold that still catches at least `target` of the fraud."""
    caught = np.sort(scores[fraud])[::-1]
    if not len(caught):
        raise ValueError("no fraud to choose a threshold on")
    needed = int(np.ceil(target * len(caught) - 1e-9))
    return float(caught[max(needed, 1) - 1])


def recall_at_ratio(scores: Floats, fraud: Bools, ratio: float = 5) -> float:
    """Toloka's 'fraud caught': recall of the longest alert list with at most `ratio` legit per fraud."""
    order = np.argsort(-scores, kind="stable")
    s, y = scores[order], fraud[order]
    ends = np.flatnonzero(np.r_[s[1:] != s[:-1], True])  # equal scores are never split
    tp = np.cumsum(y)[ends]
    fp = np.cumsum(~y)[ends]
    ok = np.flatnonzero((tp > 0) & (fp <= ratio * tp))
    return float(tp[ok[-1]] / tp[-1]) if len(ok) else 0.0


def threshold_grid(*exact: float) -> npt.NDArray[np.float64]:
    """Steps of 0.0001, finer ones near 0 and 1 where weighted models put many scores, and `exact`."""
    logits = np.linspace(-16, 16, 2001)
    return np.unique(np.r_[np.round(np.arange(10_001) / 10_000, 4), 1 / (1 + np.exp(-logits)), exact])


def threshold_table(
    scores: Floats, fraud: Bools, declined: Bools, amount: Floats, grid: npt.NDArray[np.float64]
) -> dict[str, npt.NDArray[np.generic]]:
    """Confusion counts and dollars at every threshold of the grid. Refunds count as zero dollars.

    `tp`, `fp`, `fn` and `tn` cover every transaction. Each is also split into `_approved` and
    `_declined`, and dollars exist only split: money moved on approved transactions alone, so a missed
    fraud that was declined anyway cost nothing.
    """
    dollars = np.maximum(amount, 0)

    def split_at(keep: Bools) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], int, float]:
        """Count and dollars at or above each threshold, then in total."""
        order = np.argsort(scores[keep])
        below = np.searchsorted(scores[keep][order].astype(np.float64), grid, side="left")
        running = np.r_[0.0, np.cumsum(dollars[keep][order])]
        return len(order) - below, running[-1] - running[below], len(order), float(running[-1])

    table: dict[str, npt.NDArray[np.generic]] = {"threshold": grid}
    counts: dict[str, npt.NDArray[np.int64]] = dict.fromkeys(
        ("tp", "fp", "fn", "tn"), np.zeros(len(grid), np.int64)
    )
    for outcome, rows in (("approved", ~declined), ("declined", declined)):
        tp, caught, frauds, fraud_usd = split_at(fraud & rows)
        fp, flagged, legits, _ = split_at(~fraud & rows)
        for name, part in {"tp": tp, "fp": fp, "fn": frauds - tp, "tn": legits - fp}.items():
            counts[name] = counts[name] + part
            table[f"{name}_{outcome}"] = part
        table[f"fraud_caught_usd_{outcome}"] = caught
        table[f"fraud_missed_usd_{outcome}"] = fraud_usd - caught
        table[f"legit_flagged_usd_{outcome}"] = flagged
    return {**table, **counts}


def as_table(columns: dict[str, npt.NDArray[np.generic]], view: str) -> pa.Table:
    table = pa.table(columns)
    return table.append_column("view", pa.array([view] * len(table)))


def correct_for_weight(score: float, weight: float) -> float:
    """Undo the loss weight: a model trained with fraud counted `weight` times overstates its odds by it."""
    return score / (score + weight * (1 - score))


def _logit(score: Floats) -> npt.NDArray[np.float64]:
    p = np.clip(np.asarray(score, np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def fit_platt(scores: Floats, fraud: Bools) -> dict[str, float]:
    """`a`, `b` such that sigmoid(a * logit(score) + b) is a calibrated fraud probability.

    For models whose loss cannot be undone by `correct_for_weight`, such as focal loss. It keeps the
    order of scores, so thresholds and every metric are unchanged.
    """
    from sklearn.linear_model import LogisticRegression

    x = _logit(scores)[:, None]
    fit = LogisticRegression(alpha=1e-6, max_iter=1000).fit(x, fraud.astype(int))
    return {"a": float(fit.coef_[0, 0]), "b": float(fit.intercept_[0])}


def to_probability(score: float, spec: dict[str, Any]) -> float:
    """Turn a model's score into a fraud probability, as its training run recorded how to."""
    if spec["method"] == "prior-correction":
        return correct_for_weight(score, spec["weight"])
    if spec["method"] == "platt":
        z = spec["a"] * float(_logit(np.array([score]))[0]) + spec["b"]
        return float(1 / (1 + np.exp(-z)))
    raise ValueError(f"unknown probability method {spec['method']!r}")
