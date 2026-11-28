import numpy as np
import pytest

from src.anomaly_eval import evaluate_anomalies


def test_evaluator_counts_detection_outcomes():
    actual = np.array([True, True, False, False])
    predicted = np.array([True, False, True, False])

    result = evaluate_anomalies(actual, predicted)

    assert result["true_positive"] == 1
    assert result["false_positive"] == 1
    assert result["false_negative"] == 1
    assert result["true_negative"] == 1
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(0.5)
    assert result["f1"] == pytest.approx(0.5)


def test_evaluator_rejects_different_shapes():
    with pytest.raises(ValueError, match="same shape"):
        evaluate_anomalies(np.array([True]), np.array([True, False]))


def test_evaluator_rejects_empty_inputs():
    with pytest.raises(ValueError, match="at least one"):
        evaluate_anomalies(np.array([], dtype=bool), np.array([], dtype=bool))
