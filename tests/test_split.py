import pytest

from src.data import generate_metrics
from src.split import chronological_split


def test_split_is_chronological_and_non_overlapping():
    data = generate_metrics(periods=100)
    train, validation, test = chronological_split(data)

    assert len(train) + len(validation) + len(test) == len(data)
    assert train["timestamp"].max() < validation["timestamp"].min()
    assert validation["timestamp"].max() < test["timestamp"].min()


def test_split_has_expected_approximate_sizes():
    data = generate_metrics(periods=100)
    train, validation, test = chronological_split(data)

    assert len(train) == 70
    assert len(validation) == 15
    assert len(test) == 15


def test_split_rejects_unsorted_data():
    data = generate_metrics(periods=10).iloc[::-1].reset_index(drop=True)

    with pytest.raises(ValueError, match="sorted"):
        chronological_split(data)


def test_split_rejects_invalid_fractions():
    data = generate_metrics(periods=10)

    with pytest.raises(ValueError, match="less than 1"):
        chronological_split(data, train_fraction=0.8, validation_fraction=0.2)
