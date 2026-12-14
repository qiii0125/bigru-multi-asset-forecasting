# Multi-Asset Financial Forecasting with Bidirectional GRU

Empirical benchmark of a single-layer Bidirectional GRU (BiGRU) model across 8 financial time-series datasets spanning 4 asset classes: cryptocurrencies (`BTC`, `ETH`, `XRP`, `SOL`), precious metals (`GOLD`), energy commodities (`BRENT_OIL`, `CRUDE_OIL`), and foreign exchange (`USD_IDR`), covering daily close prices from 2020-04-10 to 2026-10-30.

## Methodology

- **Chronological split:** 80% training and 20% testing per asset with no random shuffling (`shuffle=False` on the 10% validation slice inside training).
- **Leakage-free scaling:** `MinMaxScaler` is fitted strictly on the training partition before transforming the test sequence.
- **Windowing:** 60-day look-back horizon (`LOOK_BACK = 60`) predicting the next closing price.
- **Architecture:** `Bidirectional(GRU(64)) -> Dropout(0.2) -> Dense(1)`, compiled with Adam (`lr = 0.001`), MSE loss, batch size 32, max 50 epochs, and `EarlyStopping(patience=10, restore_best_weights=True)` seeded with `SEED = 42`.
- **Baseline comparison:** Every asset is compared against a Naive Persistence baseline ($\hat{y}_t = y_{t-1}$) and evaluated with directional accuracy (day-over-day sign agreement).

## Benchmark Results (BiGRU vs Naive Persistence)

All values below are computed directly from the saved test-set predictions in `results/predictions/` using `python evaluate_saved.py`.

| Asset | Class | Test Days | BiGRU RMSE | Naive RMSE | BiGRU MAPE | Naive MAPE | BiGRU R2 | Directional Acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| BTC | Crypto | 479 | 2023.5654 | 1828.1404 | 1.77% | 1.53% | 0.9885 | 48.74% |
| ETH | Crypto | 479 | 118.8252 | 100.5162 | 2.93% | 2.28% | 0.9816 | 50.21% |
| XRP | Crypto | 479 | 0.0810 | 0.0723 | 2.88% | 2.36% | 0.9863 | 48.54% |
| SOL | Crypto | 479 | 5.7246 | 5.1218 | 3.02% | 2.63% | 0.9859 | 47.70% |
| GOLD | Metals | 331 | 98.7378 | 76.4200 | 1.63% | 1.19% | 0.9575 | 47.58% |
| BRENT_OIL | Energy | 331 | 4.0137 | 2.9366 | 3.36% | 2.18% | 0.9483 | 48.18% |
| CRUDE_OIL | Energy | 330 | 7.4448 | 2.8269 | 6.66% | 2.24% | 0.7875 | 49.24% |
| USD_IDR | Forex | 342 | 105.3023 | 80.2269 | 0.46% | 0.30% | 0.9704 | 46.92% |

### Key Analytical Finding

High $R^2$ values on raw price levels (0.95 to 0.99 across seven of eight assets) do not indicate predictive alpha on their own. Comparing against the Naive Persistence baseline shows that univariate next-day close prediction tracks the previous price closely, yet still exhibits higher RMSE and MAPE than persistence across all eight series, with directional accuracy near 50% (46.92% to 50.21%).

Two structural factors explain this behavior:
1. Univariate daily close series behave close to a random walk, so minimizing MSE on price levels rewards lag-1 smoothing rather than directional forecasting.
2. Distribution shift in the test period (for example, new price highs in BTC and Gold beyond the training scaler's `[0, 1]` range) causes slight compression bias in recurrent outputs.

Follow-up directions include modeling stationary log-returns instead of raw prices, adding multivariate exogenous features (volume, realized volatility, order-flow or macro indicators), and evaluating with rolling walk-forward cross-validation.

## Visual Summary

![Four-Class Indexed Comparison](results/figures/panel_aktual_prediksi_4kelas_aset.png)

![MAPE Comparison Across 8 Assets](results/figures/perbandingan_MAPE_8aset.png)

## Project Structure

```text
bigru-multi-asset-forecasting/
├── data/                        # 8 Yahoo Finance historical CSV datasets
├── results/
│   ├── figures/                 # Loss curves, actual-vs-forecast plots, and summary panels
│   ├── metrics/                 # Dataset summary and BiGRU vs Naive benchmark CSVs
│   └── predictions/             # Saved test-set predictions per asset
├── src/
│   ├── config.py                # Asset registry and ExperimentConfig dataclass
│   ├── data.py                  # Multi-header CSV parser, leakage-free scaler, windowing
│   ├── metrics.py               # MAE, MSE, RMSE, MAPE, R2, directional accuracy, naive baseline
│   ├── model.py                 # TensorFlow/Keras BiGRU architecture builder
│   └── plotting.py              # Publication-resolution (300 DPI) matplotlib charts
├── tests/
│   └── test_metrics_and_data.py # Unit tests for metrics, windowing, and all 8 CSV datasets
├── evaluate_saved.py            # Recomputes benchmark table from saved predictions
├── train.py                     # CLI entry point to retrain all or selected assets
├── .github/workflows/ci.yml
└── requirements.txt
```

## Usage

Run unit tests and recompute the benchmark table from saved predictions (requires only the Python standard library):

```bash
python -m unittest discover -s tests -v
python evaluate_saved.py
```

Retrain the BiGRU models from scratch (requires TensorFlow, pandas, scikit-learn, and matplotlib):

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train.py --assets BTC ETH GOLD --epochs 50
```
