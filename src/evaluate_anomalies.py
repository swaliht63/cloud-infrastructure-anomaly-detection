import json

from src.anomaly import detect_anomalies
from src.anomaly_eval import evaluate_anomalies
from src.data import generate_metrics


def main() -> None:
    data = generate_metrics()

    results = detect_anomalies(
        data["cpu_utilization"],
        window=12,
        threshold=3.5,
    )

    report = evaluate_anomalies(
        actual=data["synthetic_incident"].to_numpy(),
        predicted=results["is_anomaly"].to_numpy(),
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
