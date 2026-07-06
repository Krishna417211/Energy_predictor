"""Pydantic request/response models for the Energy Predictor API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """A single meter reading to predict energy consumption for."""

    global_active_power: float = Field(
        ...,
        ge=0,
        description="Household global minute-averaged active power (kilowatts).",
        json_schema_extra={"example": 2.5},
    )
    global_intensity: float = Field(
        ...,
        ge=0,
        description="Household global minute-averaged current intensity (amperes).",
        json_schema_extra={"example": 10.4},
    )
    hour: int = Field(
        ...,
        ge=0,
        le=23,
        description="Hour of the day the reading was taken (0-23).",
        json_schema_extra={"example": 18},
    )


class PredictResponse(BaseModel):
    energy_consumed: float = Field(
        ..., description="Predicted energy consumed (kWh-equivalent)."
    )
    unit: str = "kWh"
    model_version: str


class BatchPredictRequest(BaseModel):
    items: list[PredictRequest]


class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    version: str
    trained_at: str
    n_rows: int
    metrics: dict
    features: list[str]
