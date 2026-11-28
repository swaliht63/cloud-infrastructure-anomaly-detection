from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib

from src.data import generate_metrics
from src.forecast import evaluate_persistence, evaluate_seasonal_naive
from src.model import evaluate_forecaster, fit_ridge_forecaster
from src.split import chronological_split


def main() -> None:
    data = generate_metrics()
    train, validation, test = chronological_split(data)

    metric = "cpu_utilization"
    lookback = 12
    horizon = 12
    alpha = 1.0

    # Fit the learned candidate only on the training period.
    model = fit_ridge_forecaster(
        train,
        metric=metric,
        lookback=lookback,
        horizon=horizon,
        alpha=alpha,
    )

    # Compare candidates on the same validation period.
    validation_results = {
        "persistence": evaluate_persistence(
            validation, metric=metric, lookback=lookback, horizon=horizon
        ),
        "seasonal_naive_24h": evaluate_seasonal_naive(
            validation, metric=metric, horizon=horizon, season_length=288
        ),
        "ridge": evaluate_forecaster(
            model,
            validation,
            metric=metric,
            lookback=lookback,
            horizon=horizon,
        ),
    }

    # Fingerprint the data and configuration to help identify this run.
    data_csv = data.to_csv(index=False).encode("utf-8")
    data_sha256 = hashlib.sha256(data_csv).hexdigest()

    run_config = {
        "metric": metric,
        "lookback_steps": lookback,
        "forecast_horizon_steps": horizon,
        "sampling_interval_minutes": 5,
        "ridge_alpha": alpha,
        "seed": 42,
        "data_sha256": data_sha256,
    }
    config_json = json.dumps(run_config, sort_keys=True).encode("utf-8")
    version = hashlib.sha256(config_json).hexdigest()[:12]

    artifact_dir = Path("artifacts") / f"candidate-{version}"
    artifact_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, artifact_dir / "model.joblib")

    metadata = {
        "model_version": f"candidate-{version}",
        "status": "candidate_pending_review",
        "model_type": "sklearn.linear_model.Ridge",
        "config": run_config,
        "validation_metrics": validation_results,
        "data_rows": len(data),
        "train_rows": len(train),
        "validation_rows": len(validation),
        "test_rows_reserved": len(test),
        "note": (
            "Synthetic-data candidate only. Test partition was not used "
            "for fitting or validation-based selection."
        ),
    }
    (artifact_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(metadata, indent=2))
    print(f"\nSaved candidate artifact to: {artifact_dir}")


if __name__ == "__main__":
    main()