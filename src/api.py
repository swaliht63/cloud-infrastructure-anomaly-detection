import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import secrets
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

import logging
import time
import uuid

from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer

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

logger = logging.getLogger("uvicorn.error")

REQUESTS = Counter(
    "api_http_requests_total",
    "HTTP requests completed",
    ["method", "route", "status"],
)
LATENCY = Histogram(
    "api_http_request_duration_seconds",
    "HTTP request duration in seconds",
    ["method", "route"],
)

metrics_bearer = HTTPBearer(auto_error=False)


def require_metrics_key(
    credentials: HTTPAuthorizationCredentials | None = Depends(metrics_bearer),
):
    expected = os.environ.get("METRICS_API_KEY")

    if not expected:
        raise HTTPException(
            status_code=503,
            detail="Metrics access is not configured",
        )

    if (
        credentials is None
        or credentials.scheme.lower() != "bearer"
        or not secrets.compare_digest(credentials.credentials, expected)
    ):
        raise HTTPException(status_code=401, detail="Invalid or missing metrics key")


@app.middleware("http")
async def request_logging_middleware(request, call_next):
    request_id = uuid.uuid4().hex
    started_at = time.perf_counter()

    try:
        response = await call_next(request)
    except Exception:
        logger.exception(
            json.dumps({
                "event": "http_request",
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": 500,
                "duration_ms": round(
                    (time.perf_counter() - started_at) * 1000, 2
                ),
            })
        )
        raise

    route = getattr(request.scope.get("route"), "path", "unmatched")
    duration_seconds = time.perf_counter() - started_at

    if request.url.path != "/metrics":
        REQUESTS.labels(
            request.method, route, str(response.status_code)
        ).inc()
        LATENCY.labels(request.method, route).observe(duration_seconds)

    response.headers["X-Request-ID"] = request_id
    logger.info(
        json.dumps({
            "event": "http_request",
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "duration_ms": round(duration_seconds * 1000, 2),
        })
    )
    return response

class ForecastRequest(BaseModel):
    # The Ridge model was trained using 12 recent five-minute readings.
    cpu_history: list[float] = Field(min_length=12, max_length=12)

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_prediction_api_key(api_key: str | None = Depends(api_key_header)):
    expected_key = os.environ.get("PREDICTION_API_KEY")

    if not expected_key:
        raise HTTPException(
            status_code=503,
            detail="Prediction authentication is not configured",
        )

    if api_key is None or not secrets.compare_digest(api_key, expected_key):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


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


@app.get("/metrics", include_in_schema=False)
def metrics(_: None = Depends(require_metrics_key)):
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict")
def predict(
    request: ForecastRequest,
    _: None = Depends(require_prediction_api_key),
):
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