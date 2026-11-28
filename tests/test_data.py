import pandas as pd

from src.data import generate_metrics, validate_metrics


def test_generator_is_reproducible():
    first = generate_metrics(periods=100, seed=7)
    second = generate_metrics(periods=100, seed=7)

    pd.testing.assert_frame_equal(first, second)


def test_generator_returns_expected_columns_and_time_spacing():
    data = generate_metrics(periods=20)

    assert list(data.columns) == [
        "timestamp",
        "cpu_utilization",
        "memory_utilization",
        "request_rate",
        "latency_ms",
        "synthetic_incident",
    ]
    assert data["timestamp"].diff().dropna().eq(pd.Timedelta(minutes=5)).all()


def test_generated_data_passes_validation():
    data = generate_metrics(periods=100)

    assert validate_metrics(data) == []


def test_validator_rejects_duplicate_timestamps():
    data = generate_metrics(periods=10)
    data.loc[1, "timestamp"] = data.loc[0, "timestamp"]

    errors = validate_metrics(data)

    assert any("duplicate" in error for error in errors)


def test_validator_rejects_out_of_range_cpu():
    data = generate_metrics(periods=10)
    data.loc[3, "cpu_utilization"] = 101

    errors = validate_metrics(data)

    assert any("cpu_utilization must be between 0 and 100" in error for error in errors)
