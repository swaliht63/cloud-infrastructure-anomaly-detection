import numpy as np
import pytest

from src.data import generate_metrics
from src.forecast import (
    evaluate_persistence,
    make_windows,
    persistence_forecast,
    regression_metrics,
    seasonal_naive_forecast,
)
from src.split import chronological_split
from src.model import evaluate_forecaster, fit_ridge_forecaster


def test_make_windows_uses_past_for_features_and_future_for_target():
    values = np.arange(10, dtype=np.float32)

    X, y = make_windows(values, lookback=3, horizon=2)

    np.testing.assert_array_equal(X[0], [0, 1, 2])
    np.testing.assert_array_equal(y[0], [3, 4])
    assert X.shape == (6, 3)
    assert y.shape == (6, 2)


def test_persistence_repeats_latest_value():
    X = np.array([[1, 2, 3], [7, 8, 9]], dtype=np.float32)

    prediction = persistence_forecast(X, horizon=2)

    np.testing.assert_array_equal(prediction, [[3, 3], [9, 9]])


def test_metrics_are_correct():
    result = regression_metrics(
        np.array([[1, 3]], dtype=float),
        np.array([[2, 1]], dtype=float),
    )

    assert result["mae"] == pytest.approx(1.5)
    assert result["rmse"] == pytest.approx(np.sqrt(2.5))


def test_evaluation_works_on_held_out_test_partition():
    data = generate_metrics(periods=300)
    _, _, test = chronological_split(data)

    result = evaluate_persistence(test, lookback=12, horizon=12)

    assert set(result) == {"mae", "rmse"}
    assert result["mae"] >= 0
    assert result["rmse"] >= 0


def test_window_builder_rejects_too_short_series():
    with pytest.raises(ValueError, match="need at least"):
        make_windows(np.arange(5), lookback=3, horizon=3)


from src.forecast import seasonal_naive_forecast, evaluate_seasonal_naive


def test_seasonal_naive_uses_previous_seasons_matching_positions():
    X = np.arange(600, dtype=np.float32).reshape(2, 300)

    prediction = seasonal_naive_forecast(
        X,
        horizon=3,
        season_length=288,
    )

    np.testing.assert_array_equal(prediction, X[:, -288:-285])


def test_seasonal_naive_rejects_insufficient_history():
    X = np.ones((2, 100), dtype=np.float32)

    with pytest.raises(ValueError, match="full season"):
        seasonal_naive_forecast(X, horizon=3, season_length=288)


def test_seasonal_naive_can_be_evaluated():
    data = generate_metrics(periods=500)

    result = evaluate_seasonal_naive(
        data,
        horizon=12,
        season_length=288,
    )

    assert result["mae"] >= 0
    assert result["rmse"] >= 0


def test_ridge_forecaster_fits_and_evaluates_on_separate_partitions():
    data = generate_metrics(periods=600)
    train, validation, _ = chronological_split(data)

    model = fit_ridge_forecaster(train, lookback=12, horizon=12)
    result = evaluate_forecaster(model, validation, lookback=12, horizon=12)

    assert result["mae"] >= 0
    assert result["rmse"] >= 0
