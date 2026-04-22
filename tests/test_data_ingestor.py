"""
Unit Tests for DataIngestor — Schema Validation & Cleaning Logic
================================================================
"""

import os
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd

# Ensure project root is on path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from csv_ingestor import CSVIngestor
from data_ingestor import DataIngestor


class TestCSVColumnMatching(unittest.TestCase):
    """Test fuzzy column-name mapping."""

    def _write_csv(self, df: pd.DataFrame) -> str:
        f = tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False)
        df.to_csv(f, index=False)
        f.close()
        return f.name

    def test_standard_columns(self):
        """Standard OHLCV columns should pass through cleanly."""
        df = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=50, freq="h"),
            "open": np.random.uniform(90, 110, 50),
            "high": np.random.uniform(100, 120, 50),
            "low": np.random.uniform(80, 100, 50),
            "close": np.random.uniform(90, 110, 50),
            "volume": np.random.randint(100, 1000, 50),
        })
        # Ensure high >= low
        df["high"] = df[["open", "high", "low", "close"]].max(axis=1) + 1
        df["low"] = df[["open", "high", "low", "close"]].min(axis=1) - 1
        path = self._write_csv(df)
        ingestor = CSVIngestor(path)
        result = ingestor.ingest()
        self.assertIn("close", result.columns)
        self.assertIn("open", result.columns)
        self.assertIn("volume", result.columns)
        self.assertGreater(len(result), 0)
        os.unlink(path)

    def test_weird_column_names(self):
        """Fuzzy matching should handle unusual column names."""
        df = pd.DataFrame({
            "Date": pd.date_range("2024-01-01", periods=30, freq="h"),
            "Close Price": np.random.uniform(90, 110, 30),
            "Volume BTC": np.random.randint(100, 1000, 30),
        })
        path = self._write_csv(df)
        ingestor = CSVIngestor(path)
        result = ingestor.ingest()
        self.assertIn("close", result.columns)
        self.assertGreater(len(result), 0)
        os.unlink(path)

    def test_unix_ms_timestamps(self):
        """Unix millisecond timestamps should be correctly parsed."""
        ts = [int(pd.Timestamp(f"2024-01-01 {h:02d}:00").timestamp() * 1000) for h in range(24)]
        df = pd.DataFrame({
            "timestamp": ts,
            "close": np.random.uniform(90, 110, 24),
            "volume": np.random.randint(100, 1000, 24),
        })
        path = self._write_csv(df)
        ingestor = CSVIngestor(path)
        result = ingestor.ingest()
        self.assertEqual(result["timestamp"].dt.year.iloc[0], 2024)
        os.unlink(path)


class TestSchemaEnforcement(unittest.TestCase):
    """Test that DataIngestor enforces the canonical schema."""

    def test_canonical_columns_present(self):
        """All required columns must be present after ingestion."""
        df = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=50, freq="h"),
            "open": np.random.uniform(90, 110, 50),
            "high": np.random.uniform(100, 120, 50),
            "low": np.random.uniform(80, 100, 50),
            "close": np.random.uniform(90, 110, 50),
            "volume": np.random.randint(100, 1000, 50),
        })
        df["high"] = df[["open", "high", "low", "close"]].max(axis=1) + 1
        df["low"] = df[["open", "high", "low", "close"]].min(axis=1) - 1

        f = tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False)
        df.to_csv(f, index=False)
        f.close()

        ingestor = DataIngestor(source="csv", filepath=f.name)
        result = ingestor.get_clean_dataframe()

        for col in ["timestamp", "open", "high", "low", "close", "volume"]:
            self.assertIn(col, result.columns, f"Missing column: {col}")

        # Prices must be positive
        self.assertTrue((result["close"] > 0).all())
        os.unlink(f.name)

    def test_sorted_and_no_dupes(self):
        """Output must be sorted and duplicate-free."""
        ts = list(pd.date_range("2024-01-01", periods=20, freq="h"))
        ts.append(ts[5])  # duplicate
        np.random.shuffle(ts)  # shuffle

        df = pd.DataFrame({
            "timestamp": ts,
            "close": np.random.uniform(90, 110, len(ts)),
            "volume": np.random.randint(100, 1000, len(ts)),
        })

        f = tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False)
        df.to_csv(f, index=False)
        f.close()

        ingestor = DataIngestor(source="csv", filepath=f.name)
        result = ingestor.get_clean_dataframe()

        # No duplicates
        self.assertEqual(len(result), result["timestamp"].nunique())
        # Sorted ascending
        ts_vals = result["timestamp"].values
        self.assertTrue((ts_vals[1:] >= ts_vals[:-1]).all())
        os.unlink(f.name)


class TestOutlierRemoval(unittest.TestCase):
    """Test MAD-based outlier removal."""

    def test_spike_removed(self):
        """An extreme price spike should be removed."""
        prices = np.random.uniform(100, 101, 200)
        prices[100] = 9999  # extreme spike
        df = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=200, freq="h"),
            "close": prices,
            "volume": np.random.randint(100, 1000, 200),
        })
        f = tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False)
        df.to_csv(f, index=False)
        f.close()

        ingestor = CSVIngestor(f.name, mad_threshold=6.0)
        result = ingestor.ingest()

        # The spike should have been removed
        self.assertTrue(result["close"].max() < 500)
        os.unlink(f.name)


class TestDataReport(unittest.TestCase):
    """Test that data report is properly generated."""

    def test_report_keys(self):
        df = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=50, freq="h"),
            "close": np.random.uniform(90, 110, 50),
            "volume": np.random.randint(100, 1000, 50),
        })
        f = tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False)
        df.to_csv(f, index=False)
        f.close()

        ingestor = DataIngestor(source="csv", filepath=f.name)
        ingestor.get_clean_dataframe()

        report = ingestor.data_report
        self.assertIn("initial_rows", report)
        self.assertIn("final_rows", report)
        self.assertIn("rows_removed_pct", report)
        self.assertIn("timestamp_start", report)
        self.assertIn("timestamp_end", report)
        os.unlink(f.name)


if __name__ == "__main__":
    unittest.main()
