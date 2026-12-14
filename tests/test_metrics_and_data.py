import math
from pathlib import Path
import tempfile
import unittest

from src.config import ASSET_FILES
from src.data import (
    build_sliding_windows,
    detect_yahoo_csv_layout,
    load_close_series_csv,
)
from src.metrics import (
    calculate_directional_accuracy,
    calculate_metrics,
    naive_persistence_baseline,
)


class MetricsAndDataTestCase(unittest.TestCase):
    def test_calculate_metrics_exact_match_and_known_error(self):
        perfect = calculate_metrics([100.0, 110.0, 120.0], [100.0, 110.0, 120.0])
        self.assertEqual(perfect["MAE"], 0.0)
        self.assertEqual(perfect["RMSE"], 0.0)
        self.assertEqual(perfect["MAPE_Pct"], 0.0)
        self.assertEqual(perfect["R2"], 1.0)
        self.assertEqual(perfect["Directional_Accuracy_Pct"], 100.0)

        off = calculate_metrics([100.0, 200.0], [110.0, 190.0])
        self.assertAlmostEqual(off["MAE"], 10.0)
        self.assertAlmostEqual(off["RMSE"], 10.0)
        self.assertAlmostEqual(off["MAPE_Pct"], 7.5)

    def test_calculate_metrics_returns_nan_mape_when_actual_has_zero(self):
        result = calculate_metrics([0.0, 10.0], [1.0, 11.0])
        self.assertTrue(math.isnan(result["MAPE_Pct"]))

    def test_directional_accuracy_and_naive_persistence(self):
        # Day 1 -> 2 rises (+10), pred rises (+5) => correct
        # Day 2 -> 3 drops (-10), pred rises (+2) => wrong
        acc = calculate_directional_accuracy([100.0, 110.0, 100.0], [100.0, 105.0, 112.0])
        self.assertAlmostEqual(acc, 50.0)

        target, forecast, naive = naive_persistence_baseline([10.0, 12.0, 15.0, 14.0])
        self.assertEqual(list(target), [12.0, 15.0, 14.0])
        self.assertEqual(list(forecast), [10.0, 12.0, 15.0])
        self.assertAlmostEqual(naive["MAE"], 2.0)

    def test_build_sliding_windows_preserves_chronological_order(self):
        x_win, y_target = build_sliding_windows([1.0, 2.0, 3.0, 4.0, 5.0], look_back=3)
        self.assertEqual(x_win, [[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]])
        self.assertEqual(y_target, [4.0, 5.0])

        with self.assertRaises(ValueError):
            build_sliding_windows([1.0, 2.0], look_back=2)

    def test_detect_yahoo_csv_layout_handles_three_row_header(self):
        rows = [
            ["Price", "Close", "High", "Low", "Open", "Volume"],
            ["Ticker", "BTC-USD", "BTC-USD", "BTC-USD", "BTC-USD", "BTC-USD"],
            ["Date", "", "", "", "", ""],
            ["2024-01-01", "42000.5", "43000", "41000", "41500", "1000"],
        ]
        self.assertEqual(detect_yahoo_csv_layout(rows), (2, 0, 1))

    def test_load_close_series_filters_date_range_and_deduplicates(self):
        csv_content = (
            "Price,Close,High\n"
            "Ticker,BTC-USD,BTC-USD\n"
            "Date,,\n"
            "2020-04-09,7000,7100\n"
            "2020-04-10,7200,7300\n"
            "2020-04-10,9999,9999\n"
            "2020-04-11,7350,7400\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.csv"
            path.write_text(csv_content, encoding="utf-8")
            records = load_close_series_csv(path, "2020-04-10", "2026-10-30")
            self.assertEqual(records, [("2020-04-10", 7200.0), ("2020-04-11", 7350.0)])

    def test_all_eight_bundled_datasets_parse_cleanly(self):
        data_dir = Path(__file__).resolve().parent.parent / "data"
        for asset, filename in ASSET_FILES.items():
            path = data_dir / filename
            with self.subTest(asset=asset):
                self.assertTrue(path.exists(), f"Missing dataset: {path}")
                records = load_close_series_csv(path, "2020-04-10", "2026-10-30")
                self.assertGreater(len(records), 1000)


if __name__ == "__main__":
    unittest.main()
