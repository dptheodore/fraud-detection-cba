from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, NaiveDatetime, WithJsonSchema

from fraud_cba.constants import ModelName, View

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
    model_version: str
    score: Annotated[float, Field(description="What the threshold applies to")]
    fraud_probability: Annotated[float, Field(description="The score with the training loss weight undone")]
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


class ModelSummary(BaseModel):
    name: ModelName
    status: Literal["trained", "untrained"]
    version: str | None = None
    threshold: float | None = None
    target_recall: float | None = None
    metrics: dict[View, Topline] | None = None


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
    view: View
    operating_threshold: float
    threshold_used: Annotated[float, Field(description="The nearest threshold with exact counts")]
    pr_auc: float
    fraud_rate: Annotated[float, Field(description="Precision of flagging at random")]
    precision: Annotated[float | None, Field(description="Null when nothing is flagged")]
    recall: float
    confusion: Confusion
    pr_curve: list[CurvePoint]


class Health(BaseModel):
    status: Literal["ok"]
