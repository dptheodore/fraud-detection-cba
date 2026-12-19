"""Turn raw transactions into the numbers the models read.

Training passes 24.9M rows through `Encoder.encode`; `/predict` passes one card's recent rows through
the same method. There is deliberately no second implementation.
"""

import json
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Self

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.compute as pc

# field -> column in the dataset
VOCAB_FIELDS = {
    "chip": "use_chip",
    "mcc": "mcc",
    "merchant": "merchant_id",
    "city": "merchant_city",
    "state": "merchant_state",
    "errors": "errors",
}
FIELDS = (*VOCAB_FIELDS, "hour", "dow")
INPUT_COLUMNS = ("card", "timestamp", "amount", *VOCAB_FIELDS.values())

MIN_COUNT = 20
# Values that are rare or unseen in training share these many ids. 0 is reserved for padding.
HASH_BUCKETS = {"chip": 1, "mcc": 4, "merchant": 64, "city": 16, "state": 4, "errors": 2}

DAY = 86_400


@dataclass(frozen=True)
class Encoded:
    """Rows in (card, time) order."""

    ids: npt.NDArray[np.uint16]  # [N, len(FIELDS)]
    amount: npt.NDArray[np.float32]  # standardized signed log amount
    gap: npt.NDArray[np.float32]  # standardized log seconds since the card's previous row, 0 if none
    first: npt.NDArray[np.bool_]  # the card's first row
    card: npt.NDArray[np.int64]
    # [N, len(ENGINEERED_COLUMNS)], scaled; None when no model being run needs them
    engineered: npt.NDArray[np.float32] | None = None

    def __len__(self) -> int:
        return len(self.card)


def _codes(column: pa.ChunkedArray) -> tuple[npt.NDArray[np.int64], list[str]]:
    """Integer code per row, and the distinct values those codes stand for."""
    if pa.types.is_dictionary(column.type):
        array = column.unify_dictionaries().combine_chunks()
    else:
        array = column.combine_chunks().dictionary_encode()
    if isinstance(array, pa.ChunkedArray):
        array = array.chunk(0)
    codes = array.indices.to_numpy(zero_copy_only=False).astype(np.int64)
    return codes, [str(v).strip() for v in array.dictionary.to_pylist()]


def _seconds(table: pa.Table) -> npt.NDArray[np.int64]:
    return pc.cast(pc.cast(table["timestamp"], pa.timestamp("s")), pa.int64()).to_numpy()


def _log_amount(table: pa.Table) -> npt.NDArray[np.float64]:
    amount = table["amount"].to_numpy().astype(np.float64)
    return np.sign(amount) * np.log1p(np.abs(amount))


def _gaps(
    card: npt.NDArray[np.int64], ts: npt.NDArray[np.int64]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    first = np.r_[True, card[1:] != card[:-1]]
    gap = np.r_[0, np.diff(ts)]
    gap[first] = 0
    if (gap < 0).any():
        raise ValueError("rows must be sorted by card, then time")
    return np.log1p(gap.astype(np.float64)), first


@dataclass(frozen=True)
class Encoder:
    vocab: dict[str, list[str]]  # most frequent first, so ids also rank values by frequency
    amount_mean: float
    amount_std: float
    gap_mean: float
    gap_std: float

    @classmethod
    def fit(cls, table: pa.Table, train: npt.NDArray[np.bool_], min_count: int = MIN_COUNT) -> Self:
        """Learn vocabularies and scales from the rows where `train` is true, and from nothing else.

        The whole table is passed because a gap is measured from the card's previous row.
        """
        vocab: dict[str, list[str]] = {}
        for field, column in VOCAB_FIELDS.items():
            codes, values = _codes(table[column])
            counts: dict[str, int] = {}
            for value, count in zip(values, np.bincount(codes[train], minlength=len(values)), strict=True):
                counts[value] = counts.get(value, 0) + int(count)
            kept = [v for v, c in counts.items() if c >= min_count]
            vocab[field] = sorted(kept, key=lambda v: (-counts[v], v))
        amount = _log_amount(table)[train]
        gap, first = _gaps(table["card"].to_numpy().astype(np.int64), _seconds(table))
        gap = gap[train & ~first]
        return cls(
            vocab=vocab,
            amount_mean=float(amount.mean()),
            amount_std=float(amount.std() + 1e-6),
            gap_mean=float(gap.mean()) if len(gap) else 0.0,
            gap_std=float(gap.std() + 1e-6) if len(gap) else 1.0,
        )

    @property
    def sizes(self) -> dict[str, int]:
        """Number of ids per field, padding included."""
        sizes = {f: 1 + len(self.vocab[f]) + HASH_BUCKETS[f] for f in VOCAB_FIELDS}
        return {**sizes, "hour": 25, "dow": 8}

    def encode(self, table: pa.Table) -> Encoded:
        card = table["card"].to_numpy().astype(np.int64)
        ts = _seconds(table)
        ids = np.empty((len(card), len(FIELDS)), np.uint16)
        for j, (field, column) in enumerate(VOCAB_FIELDS.items()):
            known = {v: i for i, v in enumerate(self.vocab[field])}
            codes, values = _codes(table[column])
            per_value = [
                1 + known[v] if v in known else 1 + len(known) + zlib.crc32(v.encode()) % HASH_BUCKETS[field]
                for v in values
            ]
            ids[:, j] = np.asarray(per_value, np.uint16)[codes]
        ids[:, FIELDS.index("hour")] = 1 + (ts % DAY) // 3600
        ids[:, FIELDS.index("dow")] = 1 + (ts // DAY + 3) % 7  # 1 January 1970 was a Thursday; Monday = 1
        gap, first = _gaps(card, ts)
        gap = np.where(first, 0.0, (gap - self.gap_mean) / self.gap_std)
        return Encoded(
            ids=ids,
            amount=((_log_amount(table) - self.amount_mean) / self.amount_std).astype(np.float32),
            gap=gap.astype(np.float32),
            first=first,
            card=card,
        )

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self)))

    @classmethod
    def load(cls, path: Path) -> Self:
        return cls(**json.loads(path.read_text()))
