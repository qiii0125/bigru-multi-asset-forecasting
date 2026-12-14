from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

ASSET_FILES: Dict[str, str] = {
    "BTC": "BTC_USD V2.csv",
    "ETH": "ETH_USD V2.csv",
    "XRP": "XRP_USD V2.csv",
    "SOL": "SOL_USD V2.csv",
    "GOLD": "GOLD_USD V2.csv",
    "BRENT_OIL": "BRENT_OIL_USD V2.csv",
    "CRUDE_OIL": "CRUDE_OIL_USD V2.csv",
    "USD_IDR": "USD_IDR V2.csv",
}

ASSET_CLASSES: Dict[str, List[str]] = {
    "Crypto": ["BTC", "ETH", "XRP", "SOL"],
    "Precious Metals": ["GOLD"],
    "Energy": ["BRENT_OIL", "CRUDE_OIL"],
    "Forex": ["USD_IDR"],
}


@dataclass(frozen=True)
class ExperimentConfig:
    data_dir: Path = Path("data")
    output_dir: Path = Path("results")
    start_date: str = "2020-04-10"
    end_date: str = "2026-10-30"
    look_back: int = 60
    train_ratio: float = 0.80
    val_split: float = 0.10
    epochs: int = 50
    batch_size: int = 32
    units: int = 64
    dropout: float = 0.2
    learning_rate: float = 0.001
    early_stopping_patience: int = 10
    seed: int = 42
