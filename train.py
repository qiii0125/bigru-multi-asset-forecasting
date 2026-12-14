import argparse
import os
import warnings
from pathlib import Path
from typing import List

from src.config import ASSET_FILES, ExperimentConfig
from src.data import load_dataset, prepare_train_test_sequences
from src.metrics import calculate_metrics, naive_persistence_baseline
from src.model import build_bigru_model
from src.plotting import (
    save_four_class_panel,
    save_loss_plot,
    save_metric_comparisons,
    save_prediction_plot,
)

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


def run_asset(asset: str, file_path: Path, config: ExperimentConfig):
    import pandas as pd
    from tensorflow.keras.callbacks import EarlyStopping

    df = load_dataset(file_path, config.start_date, config.end_date, config.look_back)
    prepared = prepare_train_test_sequences(df, config.look_back, config.train_ratio)

    model = build_bigru_model(
        look_back=config.look_back,
        units=config.units,
        dropout=config.dropout,
        learning_rate=config.learning_rate,
    )
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=config.early_stopping_patience,
        restore_best_weights=True,
    )

    history = model.fit(
        prepared["x_train"],
        prepared["y_train"],
        epochs=config.epochs,
        batch_size=config.batch_size,
        validation_split=config.val_split,
        shuffle=False,
        callbacks=[early_stop],
        verbose=1,
    )

    scaler = prepared["scaler"]
    predicted_scaled = model.predict(prepared["x_test"], verbose=0)
    actual = scaler.inverse_transform(prepared["y_test"].reshape(-1, 1)).flatten()
    predicted = scaler.inverse_transform(predicted_scaled).flatten()

    bigru_metrics = calculate_metrics(actual, predicted)
    _, _, naive_metrics = naive_persistence_baseline(actual)

    figures_dir = config.output_dir / "figures"
    predictions_dir = config.output_dir / "predictions"
    figures_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)

    save_loss_plot(history, asset, figures_dir)
    save_prediction_plot(prepared["test_dates"], actual, predicted, asset, figures_dir)

    pd.DataFrame(
        {
            "Date": prepared["test_dates"],
            "Actual": actual,
            "Predicted": predicted,
            "Error": actual - predicted,
        }
    ).to_csv(predictions_dir / f"prediksi_{asset}.csv", index=False, encoding="utf-8-sig")

    eval_row = {
        "Asset": asset,
        **bigru_metrics,
        "Naive_RMSE": naive_metrics["RMSE"],
        "Naive_MAPE_Pct": naive_metrics["MAPE_Pct"],
        "Naive_R2": naive_metrics["R2"],
    }
    dataset_row = {
        "Asset": asset,
        "Total_Rows": len(df),
        "Train_Rows": prepared["train_size"],
        "Test_Rows": len(actual),
        "Start_Date": str(df["Date"].min().date()),
        "End_Date": str(df["Date"].max().date()),
    }
    plot_payload = {
        "Date": prepared["test_dates"],
        "Actual": actual,
        "Predicted": predicted,
    }
    return dataset_row, eval_row, plot_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and benchmark Bidirectional GRU across financial asset datasets."
    )
    parser.add_argument(
        "--assets",
        nargs="+",
        choices=list(ASSET_FILES.keys()),
        default=list(ASSET_FILES.keys()),
        help="Subset of assets to train (defaults to all 8 assets).",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--look-back", type=int, default=60)
    parser.add_argument("--units", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    import numpy as np
    import pandas as pd
    import tensorflow as tf

    args = parse_args()
    config = ExperimentConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        look_back=args.look_back,
        units=args.units,
        seed=args.seed,
    )

    np.random.seed(config.seed)
    tf.random.set_seed(config.seed)

    dataset_rows: List[dict] = []
    eval_rows: List[dict] = []
    prediction_results = {}

    for asset in args.assets:
        csv_path = config.data_dir / ASSET_FILES[asset]
        print(f"Training BiGRU for {asset} ({csv_path})...")
        dataset_row, eval_row, payload = run_asset(asset, csv_path, config)
        dataset_rows.append(dataset_row)
        eval_rows.append(eval_row)
        prediction_results[asset] = payload

    metrics_dir = config.output_dir / "metrics"
    figures_dir = config.output_dir / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(dataset_rows).to_csv(
        metrics_dir / "dataset_summary.csv", index=False, encoding="utf-8-sig"
    )
    df_eval = pd.DataFrame(eval_rows)
    df_eval.to_csv(
        metrics_dir / "bigru_vs_naive_benchmark.csv", index=False, encoding="utf-8-sig"
    )

    save_metric_comparisons(df_eval, figures_dir)
    save_four_class_panel(prediction_results, figures_dir)
    print(f"Completed {len(eval_rows)} assets. Outputs saved to {config.output_dir}.")


if __name__ == "__main__":
    main()
