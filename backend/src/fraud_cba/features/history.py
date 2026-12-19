"""Windows over a card's history. A window never holds a row later than the one it ends at."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from fraud_cba.constants import WINDOW
from fraud_cba.features.encode import FIELDS, Encoded

NUMERIC = ("amount", "gap", "first")


@dataclass(frozen=True)
class Windows:
    ids: npt.NDArray[np.int32]  # [B, L, len(FIELDS)], 0 = padding
    numeric: npt.NDArray[np.float32]  # [B, L, len(NUMERIC)], plus the engineered columns if asked for
    length: npt.NDArray[np.int64]  # [B] real steps; the window's last transaction is at length - 1
    rows: npt.NDArray[np.int64]  # [B, L] source row of each step, -1 = padding


class CardHistory:
    def __init__(self, encoded: Encoded):
        self.encoded = encoded
        starts = np.flatnonzero(encoded.first)
        self.card_start = np.repeat(starts, np.diff(np.r_[starts, len(encoded)]))

    def step_width(self, engineered: bool) -> int:
        e = self.encoded
        return len(NUMERIC) + (e.engineered.shape[1] if engineered and e.engineered is not None else 0)

    def step_features(
        self, engineered: bool, rows: npt.NDArray[np.int64] | slice = slice(None)
    ) -> npt.NDArray[np.float32]:
        """The numbers each of `rows` carries: `NUMERIC`, then the engineered columns if `engineered`."""
        e = self.encoded
        parts = [e.amount[rows, None], e.gap[rows, None], e.first[rows, None].astype(np.float32)]
        if engineered:
            if e.engineered is None:
                raise ValueError("these rows were encoded without engineered features")
            parts.append(e.engineered[rows])
        return np.concatenate(parts, axis=1, dtype=np.float32)

    def window_rows(
        self, ends: npt.NDArray[np.int64], length: int = WINDOW
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        """Source row of each step of the windows ending at `ends` (-1 = padding), and their lengths.

        The only definition of which rows a window holds: the up to `length` transactions of each
        card up to and including row `ends`, padded right.
        """
        begin = np.maximum(self.card_start[ends], ends - length + 1)
        n = ends - begin + 1
        steps = np.arange(length)
        return np.where(steps < n[:, None], begin[:, None] + steps, -1), n

    def windows(self, ends: npt.NDArray[np.int64], length: int = WINDOW, engineered: bool = False) -> Windows:
        rows, n = self.window_rows(ends, length)
        real = rows >= 0
        flat = rows[real]
        ids = np.zeros((len(ends), length, len(FIELDS)), np.int32)
        ids[real] = self.encoded.ids[flat]
        numeric = np.zeros((len(ends), length, self.step_width(engineered)), np.float32)
        numeric[real] = self.step_features(engineered, flat)
        return Windows(ids, numeric, n, rows)

    def training_ends(
        self, rows: npt.NDArray[np.bool_], length: int = WINDOW
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        """Window ends that supervise every row in `rows` once, and how many last rows each supervises.

        Windows advance by half their length, so a supervised row sees at least length / 2 earlier
        rows, or all of the card's if there are fewer. A card's first window supervises all of itself.
        `rows` must be a prefix of each card, which the train split is.
        """
        ends: list[npt.NDArray[np.int64]] = []
        fresh: list[npt.NDArray[np.int64]] = []
        half = length // 2
        starts = np.flatnonzero(self.encoded.first)
        counts = np.add.reduceat(rows.astype(np.int64), starts)
        for start, count in zip(starts, counts, strict=True):
            if count == 0:
                continue
            if not rows[start : start + count].all():
                raise ValueError("training rows must be a prefix of each card's history")
            cuts = np.r_[np.arange(min(length, count), count, half), count]
            ends.append(start + cuts - 1)
            fresh.append(np.diff(np.r_[0, cuts]))
        return np.concatenate(ends), np.concatenate(fresh)
