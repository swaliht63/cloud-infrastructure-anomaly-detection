import numpy as np
import pandas as pd
import pytest

from src.anomaly import detect_anomalies
from src.data import generate_metrics


def test_detector_flags_injected_cpu_spike():
    data = generate_metrics(periods=300)
    result = detect_anomalies(data["cpu_utilization"], window=12, threshold=3.5)

    incident_start = len(data) // 2
    assert result.iloc[incident_start : incident_start + 6]["is_anomaly"].any()


def test_first_scores_are_not_anomalies_without_enough_history():
    values = pd.Series([10.0] * 20)

    result = detect_anomalies(values, window=12)

    assert result.iloc[:12]["expected"].isna().all()
    assert not result.iloc[:12]["is_anomaly"].any()


def test_anomaly_result_does_not_use_current_value_in_its_baseline():
    original = pd.Series([10.0] * 15 + [10.0])
    changed = original.copy()
    changed.iloc[-1] = 1000.0

    original_result = detect_anomalies(original, window=12)
    changed_result = detect_anomalies(changed, window=12)

    assert original_result.iloc[-1]["expected"] == changed_result.iloc[-1]["expected"]
    assert changed_result.iloc[-1]["is_anomaly"]


def test_detector_rejects_nonfinite_and_invalid_options():
    with pytest.raises(ValueError, match="finite numeric"):
        detect_anomalies(pd.Series([1.0, 2.0, np.nan]))
    with pytest.raises(ValueError, match="window"):
        detect_anomalies(pd.Series([1.0, 2.0, 3.0]), window=2)
    with pytest.raises(ValueError, match="threshold"):
        detect_anomalies(pd.Series([1.0, 2.0, 3.0]), threshold=0)
