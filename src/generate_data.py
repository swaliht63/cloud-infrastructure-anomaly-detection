from pathlib import Path

from src.data import generate_metrics, validate_metrics


def main() -> None:
    output_path = Path("data/generated/metrics.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = generate_metrics()
    errors = validate_metrics(data)

    if errors:
        raise ValueError(f"Generated data failed validation: {errors}")

    data.to_csv(output_path, index=False)
    print(f"Saved {len(data)} validated rows to {output_path}")


if __name__ == "__main__":
    main()
