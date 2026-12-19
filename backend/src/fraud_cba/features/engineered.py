"""Engineered history features: what a card did in the hours and days before each transaction.

`compute` is the only implementation. Training runs it over all 24.9M rows, the loader runs it to
fill `transaction_features`, and `/predict` runs it over one card's last 30 days for a new
transaction.

Every window covers `[t - w, t)`: a transaction exactly `w` earlier counts, while the transaction
itself and anything else at the same timestamp do not. That way a row's features never depend on
how ties at one minute are ordered, and never on the row itself.
"""

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Self

import numpy as np
import numpy.typing as npt
import polars as pl
import pyarrow as pa

from fraud_cba.features.encode import _seconds

HOUR = 3_600
DAY = 24 * HOUR

COUNT_WINDOWS = {"1h": HOUR, "6h": 6 * HOUR, "24h": DAY, "48h": 2 * DAY, "168h": 7 * DAY}
ROLLING_WINDOWS = {"24h": DAY, "7d": 7 * DAY, "30d": 30 * DAY}
VELOCITY_BASE = 30 * DAY  # the 1h spend is compared with the average hour of this period
LOOKBACK = max(*COUNT_WINDOWS.values(), *ROLLING_WINDOWS.values(), VELOCITY_BASE)

COUNTS = tuple(f"count_{w}" for w in COUNT_WINDOWS)
SUMS = tuple(f"sum_{w}" for w in COUNT_WINDOWS)
ROLLING = tuple(f"{stat}_{w}" for w in ROLLING_WINDOWS for stat in ("mean", "median", "std"))
CYCLICAL = ("hour_sin", "hour_cos", "dow_sin", "dow_cos")
ENGINEERED_COLUMNS = (*COUNTS, *SUMS, "velocity_ratio", *ROLLING, *CYCLICAL)

# Columns the scaler squashes with a signed log before standardizing. Cyclical ones are left alone.
LOGGED = (*COUNTS, *SUMS, "velocity_ratio", *ROLLING)

# Bump when a definition changes without the column names or windows changing.
REVISION = 1
FEATURE_VERSION = hashlib.sha256(
    json.dumps([ENGINEERED_COLUMNS, COUNT_WINDOWS, ROLLING_WINDOWS, VELOCITY_BASE, REVISION]).encode()
).hexdigest()[:12]


def compute(
    card: npt.NDArray[np.int64], timestamp: npt.NDArray[np.int64], amount: npt.NDArray[np.float64]
) -> npt.NDArray[np.float32]:
    """Unscaled features, `[N, len(ENGINEERED_COLUMNS)]`, for rows sorted by card, then time.

    `timestamp` is in seconds. Empty windows give 0, as does the std of fewer than two amounts.
    """
    n = len(card)
    if n and ((np.diff(card) < 0) | ((np.diff(card) == 0) & (np.diff(timestamp) < 0))).any():
        raise ValueError("rows must be sorted by card, then time")
    frame = pl.DataFrame(
        {"card": card.astype(np.int64), "ts": timestamp.astype(np.int64), "amount": amount.astype(np.float64)}
    ).with_columns(one=pl.lit(1.0, pl.Float64))

    def rolling(expr: pl.Expr, kind: str, seconds: int) -> pl.Expr:
        method = getattr(expr, f"rolling_{kind}_by")
        return method("ts", f"{seconds}i", closed="left").over("card")

    one = pl.col("one")
    amt = pl.col("amount")
    exprs: list[pl.Expr] = []
    for w, s in COUNT_WINDOWS.items():
        exprs.append(rolling(one, "sum", s).fill_null(0.0).alias(f"count_{w}"))
        exprs.append(rolling(amt, "sum", s).fill_null(0.0).alias(f"sum_{w}"))
    exprs.append(rolling(one, "sum", VELOCITY_BASE).fill_null(0.0).alias("_count_base"))
    exprs.append(rolling(amt, "sum", VELOCITY_BASE).fill_null(0.0).alias("_sum_base"))
    for w, s in ROLLING_WINDOWS.items():
        exprs.append(rolling(one, "sum", s).fill_null(0.0).alias(f"_count_{w}"))
        exprs.append(rolling(amt, "sum", s).fill_null(0.0).alias(f"_sum_{w}"))
        exprs.append(rolling(amt, "median", s).alias(f"median_{w}"))
        exprs.append(rolling(amt, "std", s).alias(f"_std_{w}"))
    out = frame.with_columns(exprs)

    def col(name: str) -> npt.NDArray[np.float64]:
        return out[name].to_numpy().astype(np.float64)

    result = np.zeros((n, len(ENGINEERED_COLUMNS)), np.float32)
    put = {name: i for i, name in enumerate(ENGINEERED_COLUMNS)}
    # Rolling sums are updated incrementally, so an emptied window can leave a trace like 1e-13.
    # Counts are exact; they decide what is empty.
    for w in COUNT_WINDOWS:
        count = np.rint(col(f"count_{w}"))
        result[:, put[f"count_{w}"]] = count
        result[:, put[f"sum_{w}"]] = np.where(count > 0, col(f"sum_{w}"), 0.0)
    base = np.where(np.rint(col("_count_base")) > 0, col("_sum_base"), 0.0)
    hour_sum = result[:, put["sum_1h"]].astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(base > 0, hour_sum / (base / (VELOCITY_BASE / HOUR)), 0.0)
    result[:, put["velocity_ratio"]] = ratio
    for w in ROLLING_WINDOWS:
        count = np.rint(col(f"_count_{w}"))
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = np.where(count > 0, col(f"_sum_{w}") / count, 0.0)
        result[:, put[f"mean_{w}"]] = mean
        result[:, put[f"median_{w}"]] = np.where(count > 0, np.nan_to_num(col(f"median_{w}")), 0.0)
        std = np.nan_to_num(col(f"_std_{w}"))
        result[:, put[f"std_{w}"]] = np.where(count > 1, np.maximum(std, 0.0), 0.0)
    minute_of_day = (timestamp % DAY) / DAY
    day_of_week = ((timestamp // DAY + 3) % 7) / 7  # 1 January 1970 was a Thursday; Monday = 0
    result[:, put["hour_sin"]] = np.sin(2 * np.pi * minute_of_day)
    result[:, put["hour_cos"]] = np.cos(2 * np.pi * minute_of_day)
    result[:, put["dow_sin"]] = np.sin(2 * np.pi * day_of_week)
    result[:, put["dow_cos"]] = np.cos(2 * np.pi * day_of_week)
    return result


def from_table(table: pa.Table) -> npt.NDArray[np.float32]:
    """`compute` on a table with the dataset's `card`, `timestamp` and `amount` columns."""
    return compute(
        table["card"].to_numpy().astype(np.int64),
        _seconds(table),
        table["amount"].to_numpy().astype(np.float64),
    )


def compute_in_chunks(
    card: npt.NDArray[np.int64],
    timestamp: npt.NDArray[np.int64],
    amount: npt.NDArray[np.float64],
    rows: int = 2_000_000,
) -> npt.NDArray[np.float32]:
    """`compute` a few million rows at a time, cut at card boundaries, to bound memory."""
    out = np.empty((len(card), len(ENGINEERED_COLUMNS)), np.float32)
    starts = np.flatnonzero(np.r_[True, card[1:] != card[:-1]])
    begin = 0
    while begin < len(card):
        # the first card start at least `rows` ahead, or the end
        after = starts[starts >= begin + rows]
        end = int(after[0]) if len(after) else len(card)
        out[begin:end] = compute(card[begin:end], timestamp[begin:end], amount[begin:end])
        begin = end
    return out


def _signed_log(x: npt.NDArray[np.floating]) -> npt.NDArray[np.float64]:
    x = x.astype(np.float64)
    return np.sign(x) * np.log1p(np.abs(x))


@dataclass(frozen=True)
class FeatureScaler:
    """Signed log, then standardization with statistics from the train split only."""

    mean: list[float]
    std: list[float]
    feature_version: str = FEATURE_VERSION

    @classmethod
    def fit(
        cls, features: npt.NDArray[np.float32], train: npt.NDArray[np.bool_], chunk: int = 1_000_000
    ) -> Self:
        """Streams over `features` in chunks, so 20M rows need no full-size copy."""
        total = np.zeros(features.shape[1])
        squares = np.zeros(features.shape[1])
        n = 0
        for i in range(0, len(features), chunk):
            part = cls._squash(features[i : i + chunk][train[i : i + chunk]])
            total += part.sum(axis=0)
            squares += (part**2).sum(axis=0)
            n += len(part)
        mean = total / max(n, 1)
        std = np.sqrt(np.maximum(squares / max(n, 1) - mean**2, 0.0)) + 1e-6
        cyclical = [ENGINEERED_COLUMNS.index(c) for c in CYCLICAL]
        mean[cyclical], std[cyclical] = 0.0, 1.0
        return cls(mean=[float(v) for v in mean], std=[float(v) for v in std])

    def transform_in_place(self, features: npt.NDArray[np.float32], chunk: int = 1_000_000) -> None:
        for i in range(0, len(features), chunk):
            features[i : i + chunk] = self.transform(features[i : i + chunk])

    @staticmethod
    def _squash(features: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
        out = features.astype(np.float64)
        logged = [ENGINEERED_COLUMNS.index(c) for c in LOGGED]
        out[:, logged] = _signed_log(out[:, logged])
        return out

    def transform(self, features: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        if self.feature_version != FEATURE_VERSION:
            raise ValueError(f"scaler is for features {self.feature_version}, code has {FEATURE_VERSION}")
        scaled = (self._squash(features) - np.asarray(self.mean)) / np.asarray(self.std)
        return scaled.astype(np.float32)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self)))

    @classmethod
    def load(cls, path: Path) -> Self:
        return cls(**json.loads(path.read_text()))
