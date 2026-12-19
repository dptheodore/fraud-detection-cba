from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Self

from fastapi import Depends, HTTPException, Query, Request
from sqlalchemy import Engine

from fraud_cba.api.curves import Evaluation
from fraud_cba.api.schemas import FeatureComparison
from fraud_cba.constants import MODEL_NAMES, VARIANTS, FeatureSet, ModelName, Variant, View
from fraud_cba.models.registry import Trained, is_trained, load_trained, variant_folder


@dataclass(frozen=True)
class State:
    engine: Engine
    models: dict[Variant, Trained]
    evaluations: dict[Variant, Evaluation]

    @classmethod
    def load(cls, engine: Engine, artifacts: Path) -> Self:
        variants = [v for v in VARIANTS if is_trained(variant_folder(artifacts, *v))]
        return cls(
            engine,
            {v: load_trained(*v, artifacts) for v in variants},
            {v: Evaluation(*v, variant_folder(artifacts, *v)) for v in variants},
        )

    def comparison(self, name: ModelName, view: View) -> FeatureComparison:
        raw, engineered = (self.evaluations.get((name, f)) for f in ("raw", "engineered"))
        r = raw.topline[view] if raw else None
        e = engineered.topline[view] if engineered else None
        return FeatureComparison(
            raw=r,
            engineered=e,
            pr_auc_change=e.pr_auc - r.pr_auc if r is not None and e is not None else None,
        )


def get_state(request: Request) -> State:
    return request.app.state.loaded


AppState = Annotated[State, Depends(get_state)]

FeatureSetQuery = Annotated[FeatureSet, Query(description="Which of the model's variants")]


def trained_variant(name: str, state: AppState, feature_set: FeatureSetQuery = "engineered") -> Variant:
    """The model in the path on the feature set asked for: 404 if there is no such model, 503 if that
    variant has not been trained."""
    for known in MODEL_NAMES:
        if known == name:
            if (known, feature_set) not in state.models:
                raise HTTPException(503, f"{name} on {feature_set} features has not been trained yet")
            return known, feature_set
    raise HTTPException(404, f"no model named {name!r}; choose from {', '.join(MODEL_NAMES)}")


TrainedVariant = Annotated[Variant, Depends(trained_variant)]
