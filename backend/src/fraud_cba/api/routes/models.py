from typing import Annotated, Any

from fastapi import APIRouter, Query

from fraud_cba.api.schemas import CompareRow, Comparison, Loss, ModelMetrics, ModelSummary, VariantSummary
from fraud_cba.api.state import AppState, TrainedVariant
from fraud_cba.constants import FEATURE_SETS, MODEL_NAMES, View

router = APIRouter(tags=["models"])


def loss_of(metadata: dict[str, Any]) -> Loss:
    """The loss a training run recorded: focal settings if it used focal loss, else the fraud weight."""
    training = metadata.get("training", {})
    if "gamma" in training:
        return Loss(kind="focal", gamma=training["gamma"], alpha=training["alpha"])
    return Loss(kind="weighted-cross-entropy", fraud_weight=metadata["fraud_weight"])


@router.get("/models")
def list_models(state: AppState) -> list[ModelSummary]:
    """Every model, and for each feature set its topline metrics on the test period."""
    summaries = []
    for name in MODEL_NAMES:
        variants = {}
        for feature_set in FEATURE_SETS:
            evaluation = state.evaluations.get((name, feature_set))
            variants[feature_set] = (
                VariantSummary(status="untrained")
                if evaluation is None
                else VariantSummary(
                    status="trained",
                    version=state.models[(name, feature_set)].version,
                    threshold=evaluation.threshold,
                    target_recall=evaluation.target_recall,
                    metrics=evaluation.topline,
                    loss=loss_of(state.models[(name, feature_set)].metadata),
                )
            )
        summaries.append(ModelSummary(name=name, variants=variants))
    return summaries


@router.get("/models/{name}/metrics")
def model_metrics(
    variant: TrainedVariant,
    state: AppState,
    threshold: Annotated[float | None, Query(ge=0, le=1, allow_inf_nan=False)] = None,
    view: View = "headline",
) -> ModelMetrics:
    """PR curve and confusion matrix on the test period, and the model's raw and engineered toplines.

    Without a threshold, the variant's own is used.
    """
    return state.evaluations[variant].at(threshold, view, state.comparison(variant[0], view))


@router.get("/compare")
def compare(state: AppState, view: View = "headline") -> Comparison:
    """Every model on raw and on engineered features: test-period toplines, PR-AUC first."""
    rows = [CompareRow(model=name, **state.comparison(name, view).model_dump()) for name in MODEL_NAMES]
    return Comparison(view=view, rows=rows)
