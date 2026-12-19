from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, NaiveDatetime, WithJsonSchema

from fraud_cba.constants import FeatureSet, ModelName, View

INT64 = 2**63 - 1

# Merchant ids do not fit in a JavaScript number, so browsers send them as strings.
MerchantId = Annotated[
    int,
    Field(ge=-INT64 - 1, le=INT64),
    WithJsonSchema({"anyOf": [{"type": "integer"}, {"type": "string", "pattern": r"^-?\d+$"}]}),
]


def to_minute(value: datetime) -> datetime:
    return value.replace(second=0, microsecond=0)


Text = Annotated[str, Field(max_length=200, pattern=r"^[^\x00]*$")]


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    card: Annotated[int, Field(ge=0, le=INT64)]
    timestamp: Annotated[
        NaiveDatetime,
        AfterValidator(to_minute),
        Field(description="Local time without a zone. Cut to the minute, the dataset's precision."),
    ]
    amount: Annotated[
        float, Field(ge=-1e7, le=1e7, allow_inf_nan=False, description="US dollars; negative is a refund")
    ]
    use_chip: Literal["Chip Transaction", "Swipe Transaction", "Online Transaction"]
    mcc: Annotated[int, Field(ge=0, le=9999)]
    merchant_id: MerchantId
    merchant_city: Text
    merchant_state: Text = ""
    errors: Text = ""


class PredictRequest(Transaction):
    transaction_id: Annotated[
        UUID | None, Field(description="Send the same id to score one transaction with several models.")
    ] = None


class Prediction(BaseModel):
    transaction_id: UUID
    model: ModelName
    feature_set: FeatureSet
    model_version: str
    score: Annotated[float, Field(description="What the threshold applies to")]
    fraud_probability: Annotated[
        float,
        Field(description="The score as a probability: the training loss weight undone, or calibrated"),
    ]
    threshold: float
    is_flagged: bool
    is_first_transaction: bool
    history_length: Annotated[int, Field(description="Earlier transactions the model could look at")]


class Topline(BaseModel):
    pr_auc: float
    precision: float
    recall: float
    fraud_caught_at_5_to_1: float
    transactions: int
    frauds: int


class Loss(BaseModel):
    """How the variant was trained to tell fraud from legit."""

    kind: Literal["weighted-cross-entropy", "focal"]
    fraud_weight: Annotated[
        float | None, Field(description="Weighted cross-entropy: how many times each fraud counts")
    ] = None
    gamma: Annotated[
        float | None, Field(description="Focal loss: how much confident answers are turned down")
    ] = None
    alpha: Annotated[
        float | None, Field(description="Focal loss: weight of fraud; legit rows get 1 - alpha")
    ] = None


class VariantSummary(BaseModel):
    status: Literal["trained", "untrained"]
    version: str | None = None
    threshold: float | None = None
    target_recall: float | None = None
    metrics: dict[View, Topline] | None = None
    loss: Loss | None = None


class ModelSummary(BaseModel):
    name: ModelName
    variants: Annotated[dict[FeatureSet, VariantSummary], Field(description="One per feature set")]


class FeatureComparison(BaseModel):
    """One model on raw and on engineered features, in one view of the test period."""

    raw: Topline | None
    engineered: Topline | None
    pr_auc_change: Annotated[
        float | None, Field(description="Engineered minus raw; null unless both trained")
    ]


class CompareRow(FeatureComparison):
    model: ModelName


class Comparison(BaseModel):
    view: View
    rows: list[CompareRow]


class Confusion(BaseModel):
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int


class CurvePoint(BaseModel):
    threshold: float
    precision: float
    recall: float


class ModelMetrics(BaseModel):
    name: ModelName
    feature_set: FeatureSet
    view: View
    operating_threshold: float
    threshold_used: Annotated[float, Field(description="The nearest threshold with exact counts")]
    pr_auc: float
    fraud_rate: Annotated[float, Field(description="Precision of flagging at random")]
    precision: Annotated[float | None, Field(description="Null when nothing is flagged")]
    recall: float
    confusion: Confusion
    pr_curve: list[CurvePoint]
    raw_vs_engineered: FeatureComparison


class Health(BaseModel):
    status: Literal["ok"]
    features: Annotated[
        Literal["current", "missing", "stale"],
        Field(description="Whether engineered features are loaded, by the feature code this API runs"),
    ]
    feature_version: str
