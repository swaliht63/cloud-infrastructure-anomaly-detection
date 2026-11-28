from __future__ import annotations

import pandas as pd


def chronological_split(
    data: pd.DataFrame,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a time-ordered frame into train, validation, and test periods."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")

    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")

    if train_fraction + validation_fraction >= 1:
        raise ValueError("train_fraction + validation_fraction must be less than 1")

    if len(data) < 3:
        raise ValueError("data must contain at least 3 rows")

    if "timestamp" not in data.columns:
        raise ValueError("data must include a timestamp column")

    timestamps = pd.to_datetime(data["timestamp"], utc=True, errors="coerce")
    if timestamps.isna().any():
        raise ValueError("timestamp contains invalid or missing values")

    if timestamps.duplicated().any():
        raise ValueError("timestamp contains duplicate values")

    if not timestamps.is_monotonic_increasing:
        raise ValueError("data must be sorted by timestamp before splitting")

    row_count = len(data)
    train_end = int(row_count * train_fraction)
    validation_end = train_end + int(row_count * validation_fraction)

    # Ensure every partition is non-empty even for small test fixtures.
    train_end = max(1, min(train_end, row_count - 2))
    validation_end = max(train_end + 1, min(validation_end, row_count - 1))

    train = data.iloc[:train_end].copy()
    validation = data.iloc[train_end:validation_end].copy()
    test = data.iloc[validation_end:].copy()

    return train, validation, test
