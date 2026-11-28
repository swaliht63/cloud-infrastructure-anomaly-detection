import json
from pathlib import Path

import joblib

from src.data import generate_metrics
from src.forecast import (
    evaluate_persistence,
    evaluate_seasonal_naive,
    make_windows,
    regression_metrics,
)
from src.split import chronological_split


def find_candidate_artifact():
    candidates = []

    for metadata_path in Path("artifacts").glob("candidate-*/metadata.json"):
        model_path = metadata_path.parent / "model.joblib"
        if model_path.exists():
            candidates.append((metadata_path, model_path))

    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected exactly one candidate with both files; found {len(candidates)}. "
            "Check the artifacts/candidate-* folders."
        )

    return candidates[0]


def main():
    metadata_path, model_path = find_candidate_artifact()
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    # Generate the same deterministic dataset and take only its final time period.
    data = generate_metrics(seed=metadata["config"]["seed"])
    _, _, test = chronological_split(data)

    metric = metadata["config"]["metric"]
    lookback = metadata["config"]["lookback_steps"]
    horizon = metadata["config"]["forecast_horizon_steps"]

    X_test, y_test = make_windows(
        test[metric].to_numpy(),
        lookback=lookback,
        horizon=horizon,
    )

    # The metadata says this artifact contains a Ridge model.
    model = joblib.load(model_path)
    ridge_predictions = model.predict(X_test)

    report = {
        "model_version": metadata["model_version"],
        "test_rows": len(test),
        "metric": metric,
        "selected_model_test": regression_metrics(y_test, ridge_predictions),
        "persistence_test": evaluate_persistence(
            test,
            metric=metric,
            lookback=lookback,
            horizon=horizon,
        ),
        "seasonal_naive_24h_test": evaluate_seasonal_naive(
            test,
            metric=metric,
            horizon=horizon,
            season_length=288,
        ),
        "note": (
            "Final test results. Do not use these results to tune settings "
            "or select a different model."
        ),
    }

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()