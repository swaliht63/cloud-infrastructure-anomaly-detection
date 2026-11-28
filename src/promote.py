import json
import math
import shutil
from pathlib import Path


# Demo criteria only; real thresholds must be agreed before evaluating candidates.
MAX_MAE_RATIO = 0.90       # Candidate MAE must be at least 10% lower than baseline.
MAX_RMSE_RATIO = 1.00       # Candidate RMSE must not be worse than baseline.


def find_candidate():
    matches = []

    for metadata_path in Path("artifacts").glob("candidate-*/metadata.json"):
        model_path = metadata_path.parent / "model.joblib"

        if model_path.exists():
            matches.append((metadata_path, model_path))

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one candidate with both files; found {len(matches)}."
        )

    return matches[0]


def main():
    metadata_path, model_path = find_candidate()
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    metrics = metadata["validation_metrics"]
    candidate = metrics["ridge"]
    baseline = metrics["persistence"]

    values = [
        candidate["mae"],
        candidate["rmse"],
        baseline["mae"],
        baseline["rmse"],
    ]

    if not all(math.isfinite(value) for value in values):
        raise ValueError("Validation metrics must all be finite.")

    checks = {
        "mae_improves_by_at_least_10_percent": (
            candidate["mae"] <= baseline["mae"] * MAX_MAE_RATIO
        ),
        "rmse_not_worse_than_baseline": (
            candidate["rmse"] <= baseline["rmse"] * MAX_RMSE_RATIO
        ),
    }

    if not all(checks.values()):
        print(json.dumps({
            "decision": "not_promoted",
            "model_version": metadata["model_version"],
            "checks": checks,
            "note": "Candidate remains unchanged in its candidate folder.",
        }, indent=2))
        return

    version = metadata["model_version"]
    approved_dir = Path("artifacts") / "approved" / version
    approved_dir.mkdir(parents=True, exist_ok=True)

    # Copy, rather than move, so the original candidate remains available.
    shutil.copy2(model_path, approved_dir / "model.joblib")

    approved_metadata = {
        **metadata,
        "status": "approved_for_demo",
        "promotion_checks": checks,
        "promotion_rule": {
            "max_candidate_to_baseline_mae_ratio": MAX_MAE_RATIO,
            "max_candidate_to_baseline_rmse_ratio": MAX_RMSE_RATIO,
        },
    }

    (approved_dir / "metadata.json").write_text(
        json.dumps(approved_metadata, indent=2),
        encoding="utf-8",
    )

    print(json.dumps({
        "decision": "promoted",
        "model_version": version,
        "approved_artifact_directory": str(approved_dir),
        "checks": checks,
        "note": (
            "Approved for this synthetic-data demo only; not production "
            "or real-world approval."
        ),
    }, indent=2))


if __name__ == "__main__":
    main()