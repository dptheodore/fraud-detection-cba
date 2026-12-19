"""Facts about the CardHistory-Fraud dataset that the rest of the code relies on."""

from typing import Literal, get_args

DATASET_REPO = "toloka/CardHistory-Fraud"
DATASET_REVISION = "71136b34bbb14fc7b6e96de86f3a8dc9c6d9ef2a"

TOTAL_ROWS = 24_937_300
TOTAL_FRAUDS = 105_740
SPLIT_ROWS = {"train": 21_766_782, "validation": 165_592, "test": 3_004_926}
SPLIT_FRAUDS = {"train": 92_822, "validation": 796, "test": 12_122}

SCENARIOS = {
    0: "legit",
    1: "IBM's original fraud",
    2: "legit trip abroad",
    3: "card-testing burst",
    4: "stolen card",
    5: "breached merchant",
    6: "legit domestic trip",
    7: "legit new subscription",
    8: "counterfeit card",
    9: "distributed testing: purchase",
    10: "network testing wave: purchase",
    11: "distributed testing: probe",
    12: "network testing wave: probe",
    13: "attempt on a blocked card",
    14: "fraudulent recurring charge",
}

# The fraud Toloka counts in its headline result: IBM's original fraud (1) and attempts on a card
# the bank has already blocked (13) are left out because single fields give them away.
HEADLINE_SCENARIOS = (3, 4, 5, 8, 9, 10, 11, 12, 14)

ModelName = Literal["logistic-regression", "xgboost", "lstm", "lstm-focal"]
MODEL_NAMES: tuple[ModelName, ...] = get_args(ModelName)

# raw: the transaction's own fields. engineered: those plus the history features in features/engineered.py.
FeatureSet = Literal["raw", "engineered"]
FEATURE_SETS: tuple[FeatureSet, ...] = get_args(FeatureSet)

# Every model is trained once per feature set.
Variant = tuple[ModelName, FeatureSet]
VARIANTS: tuple[Variant, ...] = tuple((m, f) for m in MODEL_NAMES for f in FEATURE_SETS)

View = Literal["headline", "all"]
VIEWS: tuple[View, ...] = get_args(View)

WINDOW = 128  # transactions the LSTM sees, the one being scored included
TARGET_RECALL = 0.80
