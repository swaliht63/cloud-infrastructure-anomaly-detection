from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.forecast import make_windows, regression_metrics


def fit_ridge_forecaster(
    training_data: pd.DataFrame,
    metric: str = "cpu_utilization",
    lookback: int = 12,
    horizon: int = 12,
    alpha: float = 1.0,
) -> Ridge:
    """Fit a multi-step Ridge regression forecast using past readings."""
    if metric not in training_data.columns:
        raise ValueError(f"metric column not found: {metric}")
    if alpha <= 0:
        raise ValueError("alpha must be positive")

    X, y = make_windows(
        training_data[metric].to_numpy(),
        lookback=lookback,
        horizon=horizon,
    )

    model = Ridge(alpha=alpha)
    model.fit(X, y)
    return model


def evaluate_forecaster(
    model: Ridge,
    evaluation_data: pd.DataFrame,
    metric: str = "cpu_utilization",
    lookback: int = 12,
    horizon: int = 12,
) -> dict[str, float]:
    """Evaluate a fitted model on one chronological data partition."""
    if metric not in evaluation_data.columns:
        raise ValueError(f"metric column not found: {metric}")

    X, y_true = make_windows(
        evaluation_data[metric].to_numpy(),
        lookback=lookback,
        horizon=horizon,
    )
    y_pred = model.predict(X)
    return regression_metrics(y_true, y_pred)
