"""Model artifact: feature contract, loading, and prediction.

The trained artifact is a single scikit-learn Pipeline
(StandardScaler -> PolynomialFeatures -> LinearRegression) plus metadata.
Keeping the feature order here is the single source of truth shared by both
training and serving, so they can never drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

# Feature order expected by the pipeline (notebook cell 28).
FEATURES = [
    "Global_active_power",
    "Hour",
    "Global_active_power Global_intensity",
    "Global_intensity^2",
]

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "energy_model.joblib"


def engineer(global_active_power: float, global_intensity: float, hour: int) -> list[float]:
    """Turn the three raw user inputs into the model's feature vector."""
    gap_gi = global_active_power * global_intensity
    gi_sq = global_intensity * global_intensity
    return [global_active_power, float(hour), gap_gi, gi_sq]


@dataclass
class EnergyModel:
    """Wraps a fitted pipeline and its metadata for easy serving."""

    pipeline: Any
    metrics: dict
    trained_at: str
    n_rows: int
    version: str

    @classmethod
    def load(cls, path: Path | None = None) -> "EnergyModel":
        path = path or MODEL_PATH
        if not path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {path}. "
                "Train it first with: python -m energy_predictor.train"
            )
        bundle = joblib.load(path)
        return cls(
            pipeline=bundle["pipeline"],
            metrics=bundle["metrics"],
            trained_at=bundle["trained_at"],
            n_rows=bundle["n_rows"],
            version=bundle.get("version", "1.0.0"),
        )

    def predict(self, global_active_power: float, global_intensity: float, hour: int) -> float:
        """Predict energy consumed (kWh-equivalent) for a single reading."""
        features = engineer(global_active_power, global_intensity, hour)
        return float(self.pipeline.predict([features])[0])
