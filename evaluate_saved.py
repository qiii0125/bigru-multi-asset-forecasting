"""Recompute BiGRU metrics alongside a Naive Persistence baseline from saved CSVs."""

import csv
from pathlib import Path

from src.config import ASSET_FILES
from src.metrics import calculate_metrics, naive_persistence_baseline


def evaluate_directory(predictions_dir: Path, output_csv: Path) -> list:
    rows = []
    for asset in ASSET_FILES:
        csv_path = predictions_dir / f"prediksi_{asset}.csv"
        if not csv_path.exists():
            continue

        actual = []
        predicted = []
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            for record in csv.DictReader(handle):
                actual.append(float(record["Actual"]))
                predicted.append(float(record["Predicted"]))

        bigru = calculate_metrics(actual, predicted)
        _, _, naive = naive_persistence_baseline(actual)

        rows.append(
            {
                "Asset": asset,
                "Test_Days": len(actual),
                "BiGRU_MAE": round(bigru["MAE"], 4),
                "BiGRU_RMSE": round(bigru["RMSE"], 4),
                "BiGRU_MAPE_Pct": round(bigru["MAPE_Pct"], 2),
                "BiGRU_R2": round(bigru["R2"], 4),
                "BiGRU_Dir_Acc_Pct": round(bigru["Directional_Accuracy_Pct"], 2),
                "Naive_RMSE": round(naive["RMSE"], 4),
                "Naive_MAPE_Pct": round(naive["MAPE_Pct"], 2),
                "Naive_R2": round(naive["R2"], 4),
            }
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with output_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    return rows


def main() -> None:
    base = Path(__file__).resolve().parent
    rows = evaluate_directory(
        base / "results" / "predictions",
        base / "results" / "metrics" / "bigru_vs_naive_benchmark.csv",
    )
    print(
        f"{'Asset':<10} {'N':>4} {'BiGRU RMSE':>12} {'Naive RMSE':>12} "
        f"{'BiGRU MAPE':>11} {'Naive MAPE':>11} {'BiGRU R2':>9} {'DirAcc%':>8}"
    )
    for row in rows:
        print(
            f"{row['Asset']:<10} {row['Test_Days']:>4} {row['BiGRU_RMSE']:>12.4f} "
            f"{row['Naive_RMSE']:>12.4f} {row['BiGRU_MAPE_Pct']:>10.2f}% "
            f"{row['Naive_MAPE_Pct']:>10.2f}% {row['BiGRU_R2']:>9.4f} "
            f"{row['BiGRU_Dir_Acc_Pct']:>7.2f}%"
        )


if __name__ == "__main__":
    main()
