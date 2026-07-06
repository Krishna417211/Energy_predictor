"""FastAPI service that serves the Energy Predictor model.

Run locally:
    uvicorn app.main:app --reload

Then open http://127.0.0.1:8000/docs for interactive API docs.
"""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException

# Make the src/ package importable without an install step.
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from energy_predictor.model import FEATURES, EnergyModel  # noqa: E402

from app.schemas import (  # noqa: E402
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
)

# Populated at startup.
state: dict = {"model": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        state["model"] = EnergyModel.load()
    except FileNotFoundError as exc:  # API still starts; /predict returns 503.
        print(f"[warning] {exc}")
        state["model"] = None
    yield
    state.clear()


app = FastAPI(
    title="Energy Predictor API",
    description=(
        "Predict household energy consumption from active power, current "
        "intensity, and hour of day. Built from the Energy_predictor notebook."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def _get_model() -> EnergyModel:
    model = state.get("model")
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Train it with `python -m energy_predictor.train`.",
        )
    return model


@app.get("/", tags=["meta"])
def root():
    return {
        "name": "Energy Predictor API",
        "docs": "/docs",
        "health": "/health",
        "predict": "POST /predict",
    }


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health():
    return HealthResponse(status="ok", model_loaded=state.get("model") is not None)


@app.get("/model/info", response_model=ModelInfoResponse, tags=["meta"])
def model_info():
    model = _get_model()
    return ModelInfoResponse(
        version=model.version,
        trained_at=model.trained_at,
        n_rows=model.n_rows,
        metrics=model.metrics,
        features=FEATURES,
    )


@app.post("/predict", response_model=PredictResponse, tags=["predict"])
def predict(req: PredictRequest):
    model = _get_model()
    value = model.predict(req.global_active_power, req.global_intensity, req.hour)
    return PredictResponse(energy_consumed=round(value, 4), model_version=model.version)


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["predict"])
def predict_batch(req: BatchPredictRequest):
    model = _get_model()
    preds = [
        PredictResponse(
            energy_consumed=round(
                model.predict(i.global_active_power, i.global_intensity, i.hour), 4
            ),
            model_version=model.version,
        )
        for i in req.items
    ]
    return BatchPredictResponse(predictions=preds)
