from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Self

from fastapi import Depends, HTTPException, Request
from sqlalchemy import Engine

from fraud_cba.api.curves import Evaluation
from fraud_cba.constants import MODEL_NAMES, ModelName
from fraud_cba.models.registry import Trained, is_trained, load_trained


@dataclass(frozen=True)
class State:
    engine: Engine
    models: dict[ModelName, Trained]
    evaluations: dict[ModelName, Evaluation]

    @classmethod
    def load(cls, engine: Engine, artifacts: Path) -> Self:
        names: list[ModelName] = [n for n in MODEL_NAMES if is_trained(artifacts / n)]
        return cls(
            engine,
            {n: load_trained(n, artifacts) for n in names},
            {n: Evaluation(n, artifacts / n) for n in names},
        )


def get_state(request: Request) -> State:
    return request.app.state.loaded


AppState = Annotated[State, Depends(get_state)]


def trained_name(name: str, state: AppState) -> ModelName:
    """The model in the path, or 404 if there is no such model and 503 if it has not been trained."""
    for known in MODEL_NAMES:
        if known == name:
            if known not in state.models:
                raise HTTPException(503, f"{name} has not been trained yet")
            return known
    raise HTTPException(404, f"no model named {name!r}; choose from {', '.join(MODEL_NAMES)}")


TrainedName = Annotated[ModelName, Depends(trained_name)]
