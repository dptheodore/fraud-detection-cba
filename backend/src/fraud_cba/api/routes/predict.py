from fastapi import APIRouter, HTTPException

from fraud_cba.api.schemas import Prediction, PredictRequest
from fraud_cba.api.scoring import TransactionConflict, score_transaction
from fraud_cba.api.state import AppState, TrainedName
from fraud_cba.evaluation.metrics import correct_for_weight

router = APIRouter(tags=["predict"])


@router.post("/predict/{name}")
def predict(name: TrainedName, body: PredictRequest, state: AppState) -> Prediction:
    """Score a transaction against its card's history. The transaction becomes part of that history."""
    trained = state.models[name]
    threshold = state.evaluations[name].threshold
    try:
        with state.engine.begin() as connection:
            scored = score_transaction(connection, trained, body, body.transaction_id)
    except TransactionConflict as error:
        raise HTTPException(409, f"transaction_id {error} was used for a different transaction") from error
    return Prediction(
        transaction_id=scored.transaction_id,
        model=name,
        model_version=trained.version,
        score=scored.score,
        fraud_probability=correct_for_weight(scored.score, trained.metadata["fraud_weight"]),
        threshold=threshold,
        is_flagged=scored.score >= threshold,
        is_first_transaction=scored.history_length == 0,
        history_length=scored.history_length,
    )
