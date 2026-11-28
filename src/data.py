from __future__ import annotations

import numpy as np
import pandas as pd


METRIC_COLUMNS = [
    "cpu_utilization",
    "memory_utilization",
    "request_rate",
    "latency_ms",
]


def generate_metrics(
    periods: int = 30 * 24 * 12,
    seed: int = 42,
    start: str = "2025-01-01T00:00:00Z",
) -> pd.DataFrame:
    """Generate reproducible synthetic service metrics at five-minute intervals."""
    if periods < 1:
        raise ValueError("periods must be at least 1")

    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(start=start, periods=periods, freq="5min", tz="UTC")
    step = np.arange(periods)

    # Daily and weekly patterns make the data more realistic than pure noise.
    daily = np.sin(2 * np.pi * step / (24 * 12))
    weekly = np.sin(2 * np.pi * step / (7 * 24 * 12))

    request_rate = (
        120
        + 35 * daily
        + 18 * weekly
        + rng.normal(0, 7, periods)
    )
    request_rate = np.clip(request_rate, 1, None)

    cpu = 22 + 0.32 * request_rate + rng.normal(0, 4, periods)
    cpu = np.clip(cpu, 1, 100)

    memory = 48 + 0.018 * step + 4 * daily + rng.normal(0, 2, periods)
    memory = np.clip(memory, 1, 100)

    latency = 45 + 0.42 * cpu + 0.12 * request_rate + rng.normal(0, 8, periods)
    latency = np.clip(latency, 1, None)

    synthetic_incident = np.zeros(periods, dtype=bool)
    
    # Inject a small, deterministic incident-like spike for detector testing.
    if periods >= 12:
        incident_start = periods // 2
        incident_end = min(incident_start + 6, periods)
        synthetic_incident[incident_start:incident_end] = True
        cpu[incident_start:incident_end] = np.clip(
            cpu[incident_start:incident_end] + 35, 1, 100
        )
        latency[incident_start:incident_end] *= 2.5

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "cpu_utilization": cpu,
            "memory_utilization": memory,
            "request_rate": request_rate,
            "latency_ms": latency,
            "synthetic_incident": synthetic_incident,
        }
    )


def validate_metrics(data: pd.DataFrame) -> list[str]:
    """Return validation errors; an empty list means the frame is valid."""
    errors: list[str] = []

    required_columns = {"timestamp", *METRIC_COLUMNS}
    missing_columns = sorted(required_columns - set(data.columns))
    if missing_columns:
        return [f"Missing required columns: {', '.join(missing_columns)}"]

    timestamps = pd.to_datetime(data["timestamp"], utc=True, errors="coerce")

    if timestamps.isna().any():
        errors.append("timestamp contains invalid or missing values")
    else:
        if timestamps.duplicated().any():
            errors.append("timestamp contains duplicate values")
        if not timestamps.is_monotonic_increasing:
            errors.append("timestamp must be in increasing order")

        gaps = timestamps.diff().dropna()
        if not gaps.empty and not (gaps == pd.Timedelta(minutes=5)).all():
            errors.append("timestamps must be spaced exactly 5 minutes apart")

    for column in METRIC_COLUMNS:
        values = pd.to_numeric(data[column], errors="coerce")
        if values.isna().any():
            errors.append(f"{column} contains missing or non-numeric values")
        elif not np.isfinite(values.to_numpy(dtype=float)).all():
            errors.append(f"{column} contains non-finite values")

    for column in ("cpu_utilization", "memory_utilization"):
        if column in data.columns:
            values = pd.to_numeric(data[column], errors="coerce")
            if values.notna().all() and not values.between(0, 100).all():
                errors.append(f"{column} must be between 0 and 100")

    for column in ("request_rate", "latency_ms"):
        if column in data.columns:
            values = pd.to_numeric(data[column], errors="coerce")
            if values.notna().all() and (values < 0).any():
                errors.append(f"{column} must be non-negative")

    return errors
