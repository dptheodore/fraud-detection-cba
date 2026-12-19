from fastapi import APIRouter, HTTPException

from fraud_cba.api.schemas import Prediction, PredictRequest
from fraud_cba.api.scoring import FeaturesUnavailable, TransactionConflict, score_transaction
from fraud_cba.api.state import AppState, TrainedVariant
from fraud_cba.evaluation.metrics import to_probability

router = APIRouter(tags=["predict"])


@router.post("/predict/{name}")
def predict(variant: TrainedVariant, body: PredictRequest, state: AppState) -> Prediction:
    """Score a transaction against its card's history. The transaction becomes part of that history."""
    trained = state.models[variant]
    threshold = state.evaluations[variant].threshold
    try:
        with state.engine.begin() as connection:
            scored = score_transaction(connection, trained, body, body.transaction_id)
    except TransactionConflict as error:
        raise HTTPException(409, f"transaction_id {error} was used for a different transaction") from error
    except FeaturesUnavailable as error:
        raise HTTPException(503, str(error)) from error
    return Prediction(
        transaction_id=scored.transaction_id,
        model=variant[0],
        feature_set=variant[1],
        model_version=trained.version,
        score=scored.score,
        fraud_probability=to_probability(scored.score, trained.metadata["probability"]),
        threshold=threshold,
        is_flagged=scored.score >= threshold,
        is_first_transaction=scored.history_length == 0,
        history_length=scored.history_length,
    )
