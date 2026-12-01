from pathlib import Path
import json
import time
from typing import Optional

from fastapi import FastAPI
import joblib
import pandas as pd
from pydantic import BaseModel, Field

MODEL_PATH = Path("models") / "lgbm_energy.joblib"
METADATA_PATH = Path("models") / "metadata.json"

app = FastAPI(
    title="Data-Driven Energy API",
    description="API légère d'inférence horaire et de détection d'anomalies énergétiques (LeanOps & GreenOps)",
    version="0.1.0",
)

model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
metadata = json.loads(METADATA_PATH.read_text()) if METADATA_PATH.exists() else {}
raw_mapping = metadata.get("building_mapping", {})
building_to_code = {str(v): int(k) for k, v in raw_mapping.items()}


class EnergyFeatures(BaseModel):
    building_id: str = Field(default="Bear_education_Destiny")
    building_code: Optional[int] = Field(default=None, ge=0)
    temperature_c: float = Field(default=12.0)
    hour: int = Field(default=14, ge=0, le=23)
    day_of_week: int = Field(default=1, ge=0, le=6)
    is_weekend: int = Field(default=0, ge=0, le=1)
    month: int = Field(default=11, ge=1, le=12)
    lag_24h: float = Field(default=50.0, ge=0)
    rolling_mean_24h: float = Field(default=48.0, ge=0)
    actual_kwh: Optional[float] = Field(default=None, ge=0)
    anomaly_threshold_kwh: float = Field(default=40.0, gt=0)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
    }


@app.post("/predict")
def predict(payload: EnergyFeatures):
    start = time.perf_counter()

    code = (
        payload.building_code
        if payload.building_code is not None
        else building_to_code.get(payload.building_id, 0)
    )

    features_df = pd.DataFrame(
        [
            {
                "building_code": code,
                "temperature_c": payload.temperature_c,
                "hour": payload.hour,
                "day_of_week": payload.day_of_week,
                "is_weekend": payload.is_weekend,
                "month": payload.month,
                "lag_24h": payload.lag_24h,
                "rolling_mean_24h": payload.rolling_mean_24h,
            }
        ]
    )

    if model is not None:
        predicted_kwh = float(model.predict(features_df)[0])
    else:
        predicted_kwh = float(payload.rolling_mean_24h)

    residual_kwh = (
        abs(payload.actual_kwh - predicted_kwh)
        if payload.actual_kwh is not None
        else 0.0
    )
    is_anomaly = (
        residual_kwh > payload.anomaly_threshold_kwh
        if payload.actual_kwh is not None
        else False
    )
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    return {
        "building_id": payload.building_id,
        "building_code": code,
        "predicted_kwh": round(predicted_kwh, 2),
        "actual_kwh": payload.actual_kwh,
        "residual_kwh": round(residual_kwh, 2),
        "is_anomaly": is_anomaly,
        "latency_ms": latency_ms,
    }
