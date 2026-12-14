"""A small dataset with the real one's columns and types, so tests need no download."""

from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pyarrow as pa

from fraud_cba.constants import SCENARIOS

TEXT = pa.dictionary(pa.int32(), pa.string())
SCHEMA = pa.schema(
    {
        "row_id": pa.int64(),
        "user": pa.int64(),
        "card_index": pa.int8(),
        "card": pa.int64(),
        "timestamp": pa.timestamp("ms"),
        "amount": pa.float64(),
        "use_chip": TEXT,
        "mcc": pa.int32(),
        "merchant_id": pa.int64(),
        "merchant_city": TEXT,
        "merchant_state": TEXT,
        "errors": TEXT,
        "is_fraud": pa.int8(),
        "scenario_id": pa.int8(),
        "scenario": TEXT,
        "origin": TEXT,
        "split": TEXT,
        "episode": pa.int32(),
        "is_probe": pa.bool_(),
    }
)
PLACES = [("La Verne", "CA"), ("Monterey Park", "CA"), ("Rome", "Italy"), (' "Quoted", City', "TX")]


def transaction(card: int, timestamp: datetime, **changes: Any) -> dict[str, Any]:
    """An ordinary legit purchase, without the columns that depend on its place in the dataset."""
    return {
        "user": card // 10,
        "card_index": card % 10,
        "card": card,
        "timestamp": timestamp,
        "amount": 25.5,
        "use_chip": "Chip Transaction",
        "mcc": 5411,
        "merchant_id": 3527213246127876953,
        "merchant_city": "La Verne",
        "merchant_state": "CA",
        "errors": "",
        "is_fraud": 0,
        "scenario_id": 0,
        "scenario": SCENARIOS[0],
        "origin": "ibm",
        "split": "train",
        "episode": -1,
        "is_probe": False,
        **changes,
    }


def table(rows: list[dict[str, Any]]) -> pa.Table:
    return pa.Table.from_pylist([{"row_id": i, **r} for i, r in enumerate(rows)], schema=SCHEMA)


def dataset(cards: int = 12, per_card: int = 200, seed: int = 0) -> pa.Table:
    """Cards whose history runs train, then validation (every third card), then test.

    Frauds are large online purchases, so every model can learn them. Some rows share a minute.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for card in range(0, cards * 10, 10):
        when = datetime(2017, 1, 1, 8)
        for i in range(per_card):
            when += timedelta(minutes=int(rng.choice([0, 1, 45, 600, 3000])))
            split = "test" if i >= 0.8 * per_card else "train"
            if split == "train" and i >= 0.6 * per_card and card % 30 == 0:
                split = "validation"
            city, state = PLACES[rng.integers(len(PLACES))]
            changes: dict[str, Any] = {
                "amount": round(float(rng.lognormal(3, 1)), 2),
                "mcc": int(rng.choice([5411, 5300, 5912, 4829])),
                "merchant_id": int(rng.integers(-(2**62), 2**62)) if rng.random() < 0.1 else 10**18 + card,
                "merchant_city": city,
                "merchant_state": state,
                "errors": "Bad PIN," if rng.random() < 0.05 else "",
            }
            if rng.random() < 0.08:
                scenario = int(rng.choice([1, 3, 4, 8, 13]))
                changes |= {
                    "amount": round(float(rng.uniform(400, 900)), 2),
                    "use_chip": "Online Transaction",
                    "merchant_city": " ONLINE",
                    "merchant_state": "",
                    "is_fraud": 1,
                    "scenario_id": scenario,
                    "scenario": SCENARIOS[scenario],
                    "origin": "added",
                }
            rows.append(transaction(card, when, split=split, **changes))
    return table(rows)
