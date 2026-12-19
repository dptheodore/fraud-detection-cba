from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI
from sqlalchemy import Engine, text

from fraud_cba.api.routes import models, predict
from fraud_cba.api.schemas import Health
from fraud_cba.api.scoring import features_status
from fraud_cba.api.state import AppState, State
from fraud_cba.config import settings
from fraud_cba.db import make_engine
from fraud_cba.features.engineered import FEATURE_VERSION


def create_app(engine: Engine | None = None, artifacts: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        torch.set_num_threads(1)  # requests score one window each; more threads only add overhead
        app.state.loaded = State.load(engine or make_engine(), artifacts or settings.artifacts_dir)
        yield
        app.state.loaded.engine.dispose()

    app = FastAPI(title="Fraud-Detection-CBA", version="0.2.0", lifespan=lifespan)
    app.include_router(models.router)
    app.include_router(predict.router)

    @app.get("/health", tags=["health"])
    def health(state: AppState) -> Health:
        with state.engine.connect() as connection:
            connection.execute(text("SELECT 1"))
            features = features_status(connection)
        return Health(status="ok", features=features, feature_version=FEATURE_VERSION)

    return app


app = create_app()
