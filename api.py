"""Local REST API for process telemetry and PAD-Sim v1 research artifacts."""
import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from core import FEATURES
from monitor import Monitor

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "proposed.joblib"
TABLES = frozenset({
    "pad_sim", "metrics", "summary", "curves", "confusion", "ablation", "robustness",
    "shap", "shap_values", "shap_feature_values", "significance", "ranks", "fault_recall", "tuning",
})

app = FastAPI(
    title="Process Anomaly & Resource Analytics",
    version="1.0.0",
    description="Read-only local process monitoring and synthetic PAD-Sim v1 evaluation.",
)


@lru_cache(maxsize=1)
def get_monitor():
    return Monitor(ROOT / "runtime" / "telemetry.sqlite3")


@lru_cache(maxsize=1)
def load_model(version):
    return joblib.load(MODEL_PATH)


def model_bundle():
    try:
        return load_model(MODEL_PATH.stat().st_mtime_ns)
    except FileNotFoundError:
        return None


def records(frame):
    return json.loads(frame.to_json(orient="records", date_format="iso", date_unit="us",
                                   double_precision=15))


class ProcessReading(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    process_class: str = Field(default="unknown", max_length=60)
    cpu: float | None = Field(default=None, ge=0, description="Percent of one logical core")
    ram: float | None = Field(default=None, ge=0, le=100, description="Percent of host RAM")
    threads: int | None = Field(default=None, ge=0)
    disk_read: float | None = Field(default=None, ge=0, description="MB/s")
    disk_write: float | None = Field(default=None, ge=0, description="MB/s")


class ScoreRequest(BaseModel):
    readings: list[ProcessReading] = Field(
        min_length=1, max_length=1000,
        examples=[[{"process_class": "database", "cpu": 18, "ram": 9,
                    "threads": 60, "disk_read": 6, "disk_write": 5},
                   {"process_class": "database", "cpu": 98, "ram": 28,
                    "threads": 215, "disk_read": 46, "disk_write": 31}]],
    )


@app.get("/api/health", tags=["Service"])
def health():
    """Check API availability and model presence."""
    return {"status": "ok", "model_available": MODEL_PATH.is_file()}


@app.get("/api/live", tags=["Live telemetry"])
def live():
    """Sample running processes and return resource readings and experimental alerts."""
    bundle = model_bundle()
    rows, host = get_monitor().collect(bundle)
    return {"source": "live", "host": host, "processes": records(rows),
            "threshold": bundle["threshold"] if bundle else None}


@app.get("/api/history", tags=["Live telemetry"])
def history(hours: int = Query(default=24, ge=1, le=168)):
    """Return persistent host observations for the selected lookback window."""
    return {"source": "live", "records": records(get_monitor().history(hours))}


@app.get("/api/evaluation/{table}", tags=["Synthetic evaluation"])
def evaluation(table: str):
    """Return a named benchmark table with its column schema."""
    if table not in TABLES:
        raise HTTPException(404, "Unknown evaluation table")
    path = ARTIFACTS / f"{table}.csv"
    try:
        version = path.stat().st_mtime_ns
        frame = evaluation_frame(path, version)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        raise HTTPException(404, "Evaluation table unavailable") from None
    return {"source": "PAD-Sim v1", "columns": list(frame.columns), "records": records(frame)}


@lru_cache(maxsize=24)
def evaluation_frame(path, version):
    return pd.read_csv(path)


@app.post("/api/score", tags=["Model inference"])
def classify(request: ScoreRequest):
    """Score supplied readings with the trained synthetic model."""
    bundle = model_bundle()
    if bundle is None:
        raise HTTPException(503, "Trained model unavailable")
    frame = pd.DataFrame([row.model_dump() for row in request.readings])
    if frame[FEATURES].isna().all(axis=1).any():
        raise HTTPException(422, "Each reading needs at least one resource measurement")
    features = bundle["builder"].transform(frame, bundle["groups"])
    scores = bundle["model"].predict_proba(features)[:, 1]
    threshold = bundle["threshold"]
    return {"source": "PAD-Sim v1 model", "threshold": threshold,
            "predictions": [{"score": float(score), "alert": bool(score >= threshold)}
                            for score in scores]}
