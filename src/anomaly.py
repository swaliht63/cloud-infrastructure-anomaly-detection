from __future__ import annotations

import numpy as np
import pandas as pd


def detect_anomalies(
    values: pd.Series,
    window: int = 12,
    threshold: float = 3.5,
) -> pd.DataFrame:
    """Flag values far from a robust baseline computed only from prior readings.

    The expected value is the rolling median of the previous ``window`` values.
    The anomaly score is the absolute deviation divided by a robust scale estimate
    (1.4826 * median absolute deviation), with a one-unit floor to avoid dividing
    by zero or overreacting to nearly constant synthetic series.
    """
    if window < 3:
        raise ValueError("window must be at least 3")
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    if values.empty:
        raise ValueError("values must contain at least one observation")

    numeric = pd.to_numeric(values, errors="coerce").astype(float)
    if numeric.isna().any() or not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("values must contain only finite numeric observations")

    history = numeric.shift(1)
    expected = history.rolling(window=window, min_periods=window).median()

    def median_absolute_deviation(sample: np.ndarray) -> float:
        center = np.median(sample)
        return float(np.median(np.abs(sample - center)))

    mad = history.rolling(window=window, min_periods=window).apply(
        median_absolute_deviation, raw=True
    )
    robust_scale = (1.4826 * mad).clip(lower=1.0)
    score = (numeric - expected).abs() / robust_scale
    is_anomaly = score >= threshold

    return pd.DataFrame(
        {
            "observed": numeric,
            "expected": expected,
            "anomaly_score": score,
            "is_anomaly": is_anomaly.fillna(False).astype(bool),
        },
        index=values.index,
    )
