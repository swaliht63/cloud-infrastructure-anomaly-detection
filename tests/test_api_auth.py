import numpy as np
from fastapi.testclient import TestClient

from src import api


class FakeModel:
    def predict(self, values):
        return np.array([[30.0] * 12])


def make_client(monkeypatch, api_key="test-secret"):
    monkeypatch.setenv("PREDICTION_API_KEY", api_key)

    monkeypatch.setattr(
        api,
        "load_approved_model",
        lambda: {
            "model": FakeModel(),
            "metadata": {"model_version": "test-model"},
            "model_path": None,
        },
    )

    return TestClient(api.app)


def test_predict_rejects_missing_api_key(monkeypatch):
    with make_client(monkeypatch) as client:
        response = client.post(
            "/predict",
            json={"cpu_history": [20, 22, 21, 23, 24, 25, 24, 26, 27, 25, 28, 29]},
        )

    assert response.status_code == 401


def test_predict_rejects_incorrect_api_key(monkeypatch):
    with make_client(monkeypatch) as client:
        response = client.post(
            "/predict",
            headers={"X-API-Key": "wrong-key"},
            json={"cpu_history": [20, 22, 21, 23, 24, 25, 24, 26, 27, 25, 28, 29]},
        )

    assert response.status_code == 401


def test_predict_accepts_correct_api_key(monkeypatch):
    with make_client(monkeypatch, api_key="test-secret") as client:
        response = client.post(
            "/predict",
            headers={"X-API-Key": "test-secret"},
            json={"cpu_history": [20, 22, 21, 23, 24, 25, 24, 26, 27, 25, 28, 29]},
        )

    assert response.status_code == 200
    assert response.json()["model_version"] == "test-model"
    assert response.json()["forecast"] == [30.0] * 12