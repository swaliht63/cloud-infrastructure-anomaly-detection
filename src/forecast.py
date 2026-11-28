from __future__ import annotations

import numpy as np
import pandas as pd


def make_windows(
    values: np.ndarray,
    lookback: int = 12,
    horizon: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Build past-to-future windows from one chronological partition."""
    values = np.asarray(values, dtype=np.float32)

    if values.ndim != 1:
        raise ValueError("values must be one-dimensional")
    if lookback < 1 or horizon < 1:
        raise ValueError("lookback and horizon must be at least 1")
    if len(values) < lookback + horizon:
        raise ValueError(
            f"need at least {lookback + horizon} values to build one window"
        )

    X, y = [], []
    for end in range(lookback, len(values) - horizon + 1):
        X.append(values[end - lookback : end])
        y.append(values[end : end + horizon])

    return np.stack(X), np.stack(y)


def persistence_forecast(X: np.ndarray, horizon: int = 12) -> np.ndarray:
    """Repeat the most recent observed value across the forecast horizon."""
    X = np.asarray(X, dtype=np.float32)

    if X.ndim != 2 or X.shape[1] < 1:
        raise ValueError("X must be a 2D array with at least one time step")
    if horizon < 1:
        raise ValueError("horizon must be at least 1")

    return np.repeat(X[:, -1:], repeats=horizon, axis=1)


def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Calculate overall MAE and RMSE across all windows and horizons."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if y_true.size == 0:
        raise ValueError("metrics require at least one value")
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("metric inputs must be finite")

    errors = y_true - y_pred
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
    }


def evaluate_persistence(
    data: pd.DataFrame,
    metric: str = "cpu_utilization",
    lookback: int = 12,
    horizon: int = 12,
) -> dict[str, float]:
    """Evaluate a persistence forecast within a single chronological partition."""
    if metric not in data.columns:
        raise ValueError(f"metric column not found: {metric}")

    X, y_true = make_windows(
        data[metric].to_numpy(),
        lookback=lookback,
        horizon=horizon,
    )
    y_pred = persistence_forecast(X, horizon=horizon)
    return regression_metrics(y_true, y_pred)


def seasonal_naive_forecast(
    X: np.ndarray,
    horizon: int = 12,
    season_length: int = 288,
) -> np.ndarray:
    """Forecast each step using the same position from the previous season."""
    X = np.asarray(X, dtype=np.float32)

    if X.ndim != 2:
        raise ValueError("X must be a 2D array")
    if season_length < 1 or X.shape[1] < season_length:
        raise ValueError("X must contain at least one full season")
    if horizon < 1 or horizon > season_length:
        raise ValueError("horizon must be between 1 and season_length")

    # The last season in X corresponds to the same clock times as the
    # next season's first `horizon` values.
    return X[:, -season_length : -season_length + horizon]


def evaluate_seasonal_naive(
    data: pd.DataFrame,
    metric: str = "cpu_utilization",
    horizon: int = 12,
    season_length: int = 288,
) -> dict[str, float]:
    """Evaluate a previous-day seasonal forecast within one data partition."""
    if metric not in data.columns:
        raise ValueError(f"metric column not found: {metric}")

    X, y_true = make_windows(
        data[metric].to_numpy(),
        lookback=season_length,
        horizon=horizon,
    )
    y_pred = seasonal_naive_forecast(
        X,
        horizon=horizon,
        season_length=season_length,
    )
    return regression_metrics(y_true, y_pred)
