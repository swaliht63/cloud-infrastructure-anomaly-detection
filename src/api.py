import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


ARTIFACT_DIR = Path(
    os.environ.get("MODEL_DIR", "artifacts/approved")
)

model_bundle = {}


def load_approved_model():
    """Load exactly one approved model, from the root or one versioned folder."""
    model_dirs = []

    # Layout 1: files directly in artifacts/approved/
    if (
        (ARTIFACT_DIR / "metadata.json").is_file()
        and (ARTIFACT_DIR / "model.joblib").is_file()
    ):
        model_dirs.append(ARTIFACT_DIR)

    # Layout 2: files inside artifacts/approved/<model-version>/
    for metadata_path in ARTIFACT_DIR.glob("*/metadata.json"):
        model_dir = metadata_path.parent
        if (model_dir / "model.joblib").is_file():
            model_dirs.append(model_dir)

    if len(model_dirs) != 1:
        raise RuntimeError(
            f"Expected exactly one approved model under {ARTIFACT_DIR}; "
            f"found {len(model_dirs)} complete model folders."
        )

    model_dir = model_dirs[0]
    metadata_path = model_dir / "metadata.json"
    model_path = model_dir / "model.joblib"

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    if metadata.get("status") != "approved_for_demo":
        raise RuntimeError(
            "Model metadata does not mark this model as approved_for_demo."
        )

    # joblib uses pickle internally: only load artifacts from trusted sources.
    model = joblib.load(model_path)

    return {
        "model": model,
        "metadata": metadata,
        "model_path": model_path,
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model_bundle = load_approved_model()
    yield
    app.state.model_bundle = None


app = FastAPI(
    title="Cloud Infrastructure Forecast API",
    description="Advisory CPU forecasting; does not control infrastructure.",
    version="1.0.0",
    lifespan=lifespan,
)


class ForecastRequest(BaseModel):
    # The Ridge model was trained using 12 recent five-minute readings.
    cpu_history: list[float] = Field(min_length=12, max_length=12)


@app.get("/health")
def health():
    """Confirms that the API process responds."""
    return {"status": "ok"}


@app.get("/ready")
def ready():
    """Confirms that the approved model loaded successfully."""
    bundle = getattr(app.state, "model_bundle", None)

    if bundle is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    return {
        "status": "ready",
        "model_version": bundle["metadata"]["model_version"],
    }


@app.post("/predict")
def predict(request: ForecastRequest):
    bundle = getattr(app.state, "model_bundle", None)

    if bundle is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    values = np.asarray(request.cpu_history, dtype=float)

    if not np.isfinite(values).all():
        raise HTTPException(
            status_code=422,
            detail="cpu_history values must be finite numbers",
        )

    if (values < 0).any() or (values > 100).any():
        raise HTTPException(
            status_code=422,
            detail="cpu_history values must be between 0 and 100",
        )

    model = bundle["model"]
    prediction = model.predict(values.reshape(1, -1))[0]

    return {
        "model_version": bundle["metadata"]["model_version"],
        "metric": "cpu_utilization",
        "sampling_interval_minutes": 5,
        "forecast_horizon_minutes": 60,
        "forecast": [round(float(value), 3) for value in prediction],
        "unit": "percent",
        "advisory_only": True,
    }