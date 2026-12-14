"""Metrics on scores in [0, 1]. A transaction is flagged when its score is at or above the threshold."""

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
    scores: Floats, fraud: Bools, amount: Floats, grid: npt.NDArray[np.float64]
) -> dict[str, npt.NDArray[np.generic]]:
    """Confusion counts and dollars at every threshold of the grid. Refunds count as zero dollars."""
    dollars = np.maximum(amount, 0)

    def at_or_above(keep: Bools) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
        s = scores[keep].astype(np.float64)
        order = np.argsort(s)
        below = np.searchsorted(s[order], grid, side="left")
        total = np.r_[0.0, np.cumsum(dollars[keep][order])]
        return len(s) - below, total[-1] - total[below]

    tp, caught = at_or_above(fraud)
    fp, declined = at_or_above(~fraud)
    return {
        "threshold": grid,
        "tp": tp,
        "fp": fp,
        "fn": int(fraud.sum()) - tp,
        "tn": int((~fraud).sum()) - fp,
        "fraud_caught_usd": caught,
        "fraud_missed_usd": float(dollars[fraud].sum()) - caught,
        "legit_flagged_usd": declined,
    }


def as_table(columns: dict[str, npt.NDArray[np.generic]], view: str) -> pa.Table:
    table = pa.table(columns)
    return table.append_column("view", pa.array([view] * len(table)))


def correct_for_weight(score: float, weight: float) -> float:
    """Undo the loss weight: a model trained with fraud counted `weight` times overstates its odds by it."""
    return score / (score + weight * (1 - score))
