"""The dataset as arrays for training and evaluation, read from the verified parquet files."""

import dataclasses
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

from fraud_cba.config import settings
from fraud_cba.constants import HEADLINE_SCENARIOS, TOTAL_ROWS
from fraud_cba.data.download import download
from fraud_cba.features.encode import INPUT_COLUMNS, Encoded, Encoder, _seconds
from fraud_cba.features.engineered import (
    ENGINEERED_COLUMNS,
    FEATURE_VERSION,
    FeatureScaler,
    compute_in_chunks,
)

SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class Labels:
    fraud: npt.NDArray[np.bool_]
    scenario: npt.NDArray[np.int8]
    amount: npt.NDArray[np.float64]  # dollars
    split: npt.NDArray[np.int8]  # index into SPLITS
    declined: npt.NDArray[np.bool_]  # has an error or decline code, so no money moved

    def rows(self, split: str) -> npt.NDArray[np.int64]:
        return np.flatnonzero(self.split == SPLITS.index(split))

    @property
    def headline(self) -> npt.NDArray[np.bool_]:
        """Rows that count in the headline view: every legit row and the headline fraud."""
        return ~self.fraud | np.isin(self.scenario, HEADLINE_SCENARIOS)


def labels_from(table: pa.Table) -> Labels:
    split = table["split"].cast(pa.string()).combine_chunks()
    split_id = np.full(len(table), -1, np.int8)
    for i, name in enumerate(SPLITS):
        split_id[np.asarray(pc.equal(split, name))] = i  # pyright: ignore[reportAttributeAccessIssue]
    if (split_id < 0).any():
        raise ValueError("unknown split name")
    return Labels(
        fraud=table["is_fraud"].to_numpy().astype(bool),
        scenario=table["scenario_id"].to_numpy().astype(np.int8),
        amount=table["amount"].to_numpy().astype(np.float64),
        split=split_id,
        declined=np.asarray(table["errors"].cast(pa.string())) != "",
    )


def load(encoder: Encoder | None = None) -> tuple[Encoder, Encoded, Labels]:
    """Every row, encoded. Fits a new encoder on the train split unless one is given."""
    columns = ["row_id", *INPUT_COLUMNS, "is_fraud", "scenario_id", "split"]
    table = ds.dataset(download(), format="parquet").to_table(columns=columns)
    if not np.array_equal(table["row_id"].to_numpy(), np.arange(TOTAL_ROWS)):
        raise ValueError("rows are missing or out of order")
    labels = labels_from(table)
    encoder = encoder or Encoder.fit(table, labels.split == SPLITS.index("train"))
    return encoder, encoder.encode(table), labels


def engineered_features() -> npt.NDArray[np.float32]:
    """Unscaled engineered features of every row, computed once per FEATURE_VERSION and cached."""
    cache = settings.data_dir / "features" / f"{FEATURE_VERSION}.npy"
    if cache.exists():
        features = np.load(cache)
        if features.shape == (TOTAL_ROWS, len(ENGINEERED_COLUMNS)):
            return features
    table = ds.dataset(download(), format="parquet").to_table(
        columns=["row_id", "card", "timestamp", "amount"]
    )
    if not np.array_equal(table["row_id"].to_numpy(), np.arange(TOTAL_ROWS)):
        raise ValueError("rows are missing or out of order")
    print("computing engineered features", flush=True)
    features = compute_in_chunks(
        table["card"].to_numpy().astype(np.int64),
        _seconds(table),
        table["amount"].to_numpy().astype(np.float64),
    )
    del table
    cache.parent.mkdir(parents=True, exist_ok=True)
    partial = cache.with_suffix(".partial.npy")
    np.save(partial, features)
    partial.replace(cache)
    return features


def with_engineered(
    encoded: Encoded, labels: Labels, scaler: FeatureScaler | None = None
) -> tuple[Encoded, FeatureScaler]:
    """`encoded` with scaled engineered features, and the scaler, fitted on train rows unless given."""
    features = engineered_features()
    scaler = scaler or FeatureScaler.fit(features, labels.split == SPLITS.index("train"))
    scaler.transform_in_place(features)
    return dataclasses.replace(encoded, engineered=features), scaler
