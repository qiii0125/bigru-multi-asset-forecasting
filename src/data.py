import csv
from pathlib import Path
from typing import List, Tuple


DATE_HEADERS = {"date", "datetime", "timestamp", "tanggal"}
CLOSE_HEADERS = {"close", "adj close", "adj_close"}


def detect_yahoo_csv_layout(rows: List[List[str]]) -> Tuple[int, int, int]:
    """Locate (header_row, date_col, close_col) in Yahoo Finance multi-row CSV headers."""
    if not rows:
        raise ValueError("CSV file is empty.")

    header_row = None
    date_col = None
    for row_idx in range(min(10, len(rows))):
        for col_idx, cell in enumerate(rows[row_idx]):
            if cell.strip().lower() in DATE_HEADERS:
                header_row = row_idx
                date_col = col_idx
                break
        if header_row is not None:
            break

    if header_row is None or date_col is None:
        raise ValueError("Date header column not found in first 10 rows.")

    close_col = None
    for row_idx in (0, header_row):
        if row_idx >= len(rows):
            continue
        for col_idx, cell in enumerate(rows[row_idx]):
            if cell.strip().lower() in CLOSE_HEADERS:
                close_col = col_idx
                break
        if close_col is not None:
            break

    if close_col is None:
        raise ValueError("Close price column not found.")

    return header_row, date_col, close_col


def load_close_series_csv(
    file_path: Path, start_date: str, end_date: str
) -> List[Tuple[str, float]]:
    """Pure-Python CSV reader for unit tests and lightweight inspection."""
    with Path(file_path).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))

    header_row, date_col, close_col = detect_yahoo_csv_layout(rows)
    seen_dates = set()
    records: List[Tuple[str, float]] = []

    for row in rows[header_row + 1 :]:
        if len(row) <= max(date_col, close_col):
            continue
        date_str = row[date_col].strip()[:10]
        close_raw = row[close_col].strip()
        if not date_str or not close_raw or date_str in seen_dates:
            continue
        try:
            close_val = float(close_raw)
        except ValueError:
            continue
        if start_date <= date_str <= end_date:
            seen_dates.add(date_str)
            records.append((date_str, close_val))

    records.sort(key=lambda item: item[0])
    return records


def build_sliding_windows(
    values: List[float], look_back: int
) -> Tuple[List[List[float]], List[float]]:
    """Create (X, y) chronological windows without crossing future boundaries."""
    if look_back <= 0:
        raise ValueError("look_back must be positive.")
    if len(values) <= look_back:
        raise ValueError("Series length must exceed look_back.")

    x_windows = [values[i - look_back : i] for i in range(look_back, len(values))]
    y_targets = [values[i] for i in range(look_back, len(values))]
    return x_windows, y_targets


def load_dataset(file_path: Path, start_date: str, end_date: str, look_back: int):
    """Load and filter a Yahoo Finance CSV into a clean DataFrame."""
    import pandas as pd

    raw = pd.read_csv(file_path, header=None, dtype=str, encoding="utf-8-sig")
    preview_rows = raw.head(10).fillna("").values.tolist()
    header_row, date_col, close_col = detect_yahoo_csv_layout(preview_rows)

    data = raw.iloc[header_row + 1 :].copy()
    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(data.iloc[:, date_col], errors="coerce"),
            "Close": pd.to_numeric(data.iloc[:, close_col], errors="coerce"),
        }
    )
    df = (
        df.dropna(subset=["Date", "Close"])
        .sort_values("Date")
        .drop_duplicates(subset=["Date"])
    )
    df = df[(df["Date"] >= start_date) & (df["Date"] <= end_date)].reset_index(drop=True)

    if len(df) <= look_back + 5:
        raise ValueError(f"Insufficient rows after date filtering: {len(df)}")
    return df


def prepare_train_test_sequences(df, look_back: int, train_ratio: float):
    """Split chronologically and fit MinMaxScaler on training rows only."""
    import numpy as np
    from sklearn.preprocessing import MinMaxScaler

    values = df["Close"].values.reshape(-1, 1)
    train_size = int(len(values) * train_ratio)
    train_values = values[:train_size]

    scaler = MinMaxScaler()
    scaler.fit(train_values)
    scaled_values = scaler.transform(values)

    train_scaled = scaled_values[:train_size]
    # Prefix the test slice with the trailing look_back training points for context.
    test_scaled = scaled_values[train_size - look_back :]

    def _to_3d(series):
        x_list, y_list = build_sliding_windows(series[:, 0].tolist(), look_back)
        x_arr = np.asarray(x_list, dtype=np.float32).reshape(-1, look_back, 1)
        y_arr = np.asarray(y_list, dtype=np.float32)
        return x_arr, y_arr

    x_train, y_train = _to_3d(train_scaled)
    x_test, y_test = _to_3d(test_scaled)
    test_dates = df["Date"].iloc[train_size:].reset_index(drop=True)

    return {
        "scaler": scaler,
        "train_size": train_size,
        "x_train": x_train,
        "y_train": y_train,
        "x_test": x_test,
        "y_test": y_test,
        "test_dates": test_dates,
    }
