import json

from src.data import generate_metrics
from src.forecast import evaluate_persistence, evaluate_seasonal_naive
from src.split import chronological_split
from src.model import fit_ridge_forecaster, evaluate_forecaster


def main() -> None:
    data = generate_metrics()
    train, validation, test = chronological_split(data)

    ridge = fit_ridge_forecaster(
        train,
        metric="cpu_utilization",
        lookback=12,
        horizon=12,
    )

    ridge_validation = evaluate_forecaster(
        ridge,
        validation,
        metric="cpu_utilization",
        lookback=12,
        horizon=12,
    )

    # Neither baseline is fitted. Compare both on the same validation period.
    persistence = evaluate_persistence(
        validation,
        metric="cpu_utilization",
        lookback=12,
        horizon=12,
    )
    seasonal = evaluate_seasonal_naive(
        validation,
        metric="cpu_utilization",
        horizon=12,
        season_length=288,
    )

    report = {
        "metric": "cpu_utilization",
        "sampling_interval_minutes": 5,
        "forecast_horizon_steps": 12,
        "forecast_horizon_minutes": 60,
        "train_rows": len(train),
        "validation_rows": len(validation),
        "test_rows_reserved": len(test),
        "validation": {
            "ridge": ridge_validation,
            "persistence": persistence,
            "seasonal_naive_24h": seasonal,
        },
        "note": "Test partition is reserved for final evaluation.",
    }

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
