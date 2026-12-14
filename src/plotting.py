from pathlib import Path
from typing import Dict

from src.config import ASSET_CLASSES


def save_loss_plot(history, asset: str, figures_dir: Path) -> None:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 5))
    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title(f"Training vs Validation Loss - {asset}")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(figures_dir / f"loss_{asset}.png", dpi=300)
    plt.close()


def save_prediction_plot(dates, actual, predicted, asset: str, figures_dir: Path) -> None:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(12, 5))
    plt.plot(dates, actual, label="Actual", linewidth=1.5)
    plt.plot(dates, predicted, label="BiGRU Forecast", linewidth=1.5)
    plt.title(f"Actual vs BiGRU Forecast - {asset}")
    plt.xlabel("Date")
    plt.ylabel("Close Price")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(figures_dir / f"aktual_vs_prediksi_{asset}.png", dpi=300)
    plt.close()


def save_metric_comparisons(df_eval, figures_dir: Path) -> None:
    import matplotlib.pyplot as plt

    df_mape = df_eval.dropna(subset=["MAPE_Pct"])
    if not df_mape.empty:
        plt.figure(figsize=(12, 6))
        bars = plt.bar(df_mape["Asset"], df_mape["MAPE_Pct"])
        plt.title("BiGRU MAPE (%) Across 8 Financial Assets")
        plt.xlabel("Asset")
        plt.ylabel("MAPE (%)")
        plt.grid(axis="y", alpha=0.3)
        for bar in bars:
            val = bar.get_height()
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                val,
                f"{val:.2f}%",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        plt.tight_layout()
        plt.savefig(figures_dir / "perbandingan_MAPE_8aset.png", dpi=300)
        plt.close()

    df_r2 = df_eval.dropna(subset=["R2"])
    if not df_r2.empty:
        plt.figure(figsize=(12, 6))
        bars = plt.bar(df_r2["Asset"], df_r2["R2"])
        plt.axhline(y=0, linewidth=1, linestyle="--")
        plt.title("BiGRU R2 Score Across 8 Financial Assets")
        plt.xlabel("Asset")
        plt.ylabel("R2")
        plt.grid(axis="y", alpha=0.3)
        for bar in bars:
            val = bar.get_height()
            plt.annotate(
                f"{val:.4f}",
                (bar.get_x() + bar.get_width() / 2, val),
                xytext=(0, 3 if val >= 0 else -3),
                textcoords="offset points",
                ha="center",
                va="bottom" if val >= 0 else "top",
                fontsize=9,
            )
        plt.tight_layout()
        plt.savefig(figures_dir / "perbandingan_R2_8aset.png", dpi=300)
        plt.close()


def save_four_class_panel(prediction_results: Dict[str, dict], figures_dir: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    for ax, (class_name, assets) in zip(axes.flatten(), ASSET_CLASSES.items()):
        plotted = False
        for asset in assets:
            if asset not in prediction_results:
                continue
            res = prediction_results[asset]
            actual = res["Actual"]
            predicted = res["Predicted"]
            if len(actual) == 0 or actual[0] == 0:
                continue
            actual_idx = (actual / actual[0]) * 100
            pred_idx = (predicted / actual[0]) * 100
            ax.plot(res["Date"], actual_idx, label=f"{asset} Actual", linewidth=1.4)
            ax.plot(
                res["Date"],
                pred_idx,
                linestyle="--",
                label=f"{asset} Forecast",
                linewidth=1.4,
            )
            plotted = True

        ax.set_title(class_name)
        ax.set_xlabel("Date")
        ax.set_ylabel("Indexed Price (Start = 100)")
        ax.grid(alpha=0.3)
        ax.tick_params(axis="x", rotation=30)
        if plotted:
            ax.legend(fontsize=8)

    fig.suptitle("Actual vs BiGRU Forecast Across Four Asset Classes", fontsize=15)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(figures_dir / "panel_aktual_prediksi_4kelas_aset.png", dpi=300)
    plt.close()
