from typing import Annotated

from fastapi import APIRouter, Query

from fraud_cba.api.schemas import ModelMetrics, ModelSummary
from fraud_cba.api.state import AppState, TrainedName
from fraud_cba.constants import MODEL_NAMES, View

router = APIRouter(tags=["models"])


@router.get("/models")
def list_models(state: AppState) -> list[ModelSummary]:
    """Every model with its topline metrics on the test period."""
    summaries = []
    for name in MODEL_NAMES:
        evaluation = state.evaluations.get(name)
        if evaluation is None:
            summaries.append(ModelSummary(name=name, status="untrained"))
            continue
        summaries.append(
            ModelSummary(
                name=name,
                status="trained",
                version=state.models[name].version,
                threshold=evaluation.threshold,
                target_recall=evaluation.target_recall,
                metrics=evaluation.topline,
            )
        )
    return summaries


@router.get("/models/{name}/metrics")
def model_metrics(
    name: TrainedName,
    state: AppState,
    threshold: Annotated[float | None, Query(ge=0, le=1, allow_inf_nan=False)] = None,
    view: View = "headline",
) -> ModelMetrics:
    """PR curve and confusion matrix on the test period. Without a threshold, the model's own is used."""
    return state.evaluations[name].at(threshold, view)
