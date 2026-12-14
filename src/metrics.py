import math
from typing import Dict, Sequence, Tuple


def calculate_metrics(
    actual: Sequence[float], predicted: Sequence[float]
) -> Dict[str, float]:
    """Compute MAE, MSE, RMSE, MAPE (%), R2, and directional accuracy (%)."""
    y_true = [float(v) for v in actual]
    y_pred = [float(v) for v in predicted]
    n = len(y_true)
    if n == 0 or n != len(y_pred):
        raise ValueError("actual and predicted must be non-empty sequences of equal length.")

    errors = [a - p for a, p in zip(y_true, y_pred)]
    mae = sum(abs(e) for e in errors) / n
    mse = sum(e * e for e in errors) / n
    rmse = math.sqrt(mse)

    if any(a <= 0.0 for a in y_true):
        mape = float("nan")
    else:
        mape = (sum(abs(e) / a for e, a in zip(errors, y_true)) / n) * 100.0

    if n >= 2:
        mean_true = sum(y_true) / n
        ss_tot = sum((a - mean_true) ** 2 for a in y_true)
        ss_res = sum(e * e for e in errors)
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else float("nan")
    else:
        r2 = float("nan")

    directional_accuracy = calculate_directional_accuracy(y_true, y_pred)

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "MAPE_Pct": mape,
        "R2": r2,
        "Directional_Accuracy_Pct": directional_accuracy,
    }


def calculate_directional_accuracy(
    actual: Sequence[float], predicted: Sequence[float]
) -> float:
    """Measure how often predicted day-over-day sign matches actual sign."""
    if len(actual) < 2 or len(actual) != len(predicted):
        return float("nan")

    correct = 0
    total = len(actual) - 1
    for i in range(1, len(actual)):
        actual_dir = actual[i] - actual[i - 1]
        pred_dir = predicted[i] - actual[i - 1]
        if (actual_dir >= 0 and pred_dir >= 0) or (actual_dir < 0 and pred_dir < 0):
            correct += 1
    return (correct / total) * 100.0


def naive_persistence_baseline(
    actual: Sequence[float],
) -> Tuple[Sequence[float], Sequence[float], Dict[str, float]]:
    """Evaluate y_hat(t) = y(t - 1) on the test window as a benchmark floor."""
    y_true = [float(v) for v in actual]
    if len(y_true) < 2:
        raise ValueError("Need at least two observations for persistence baseline.")
    target = y_true[1:]
    forecast = y_true[:-1]
    return target, forecast, calculate_metrics(target, forecast)
