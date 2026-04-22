"""
Unified Data Ingestor
=====================
Single interface for CSV, Coinbase, Kraken, and YFinance data ingestion.
Produces a canonical OHLCV DataFrame regardless of source.

Usage
-----
    ingestor = DataIngestor(source="csv", filepath="data.csv")
    df = ingestor.get_clean_dataframe()

    ingestor = DataIngestor(source="coinbase", symbol="BTC-USD", interval="1h",
                            start="2024-01-01", end="2024-02-01")
    df = ingestor.get_clean_dataframe()

    ingestor = DataIngestor(source="kraken", symbol="XBTUSD", interval="1h",
                            start="2024-01-01", end="2024-02-01")
    df = ingestor.get_clean_dataframe()
"""

import logging
from typing import Dict, Optional

import pandas as pd

from csv_ingestor import CSVIngestor
from coinbase_streamer import CoinbaseDataStreamer
from kraken_streamer import KrakenDataStreamer
from yfinance_streamer import YFinanceStreamer

logger = logging.getLogger(__name__)

# Canonical required columns
_REQUIRED_COLS = ["timestamp", "open", "high", "low", "close", "volume"]

_VALID_SOURCES = {"csv", "coinbase", "kraken", "yfinance"}


class DataIngestor:
    """Unified interface for CSV, Coinbase, and Kraken data ingestion."""

    def __init__(
        self,
        source: str = "csv",
        filepath: Optional[str] = None,
        symbol: Optional[str] = None,
        interval: Optional[str] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        mad_threshold: float = 12.0,
    ):
        """
        Parameters
        ----------
        source : "csv", "coinbase", or "kraken"
        filepath : path to CSV file (required if source="csv")
        symbol : trading pair, e.g. "BTC-USD" (Coinbase) or "XBTUSD" (Kraken)
        interval : candle interval e.g. "1m", "1h", "1d"
        start / end : date strings for historical download
        mad_threshold : MAD-based outlier threshold (CSV cleaning)
        """
        self.source = source.lower()
        self.filepath = filepath
        self.symbol = symbol
        self.interval = interval
        self.start = start
        self.end = end
        self.mad_threshold = mad_threshold

        self.raw_df: Optional[pd.DataFrame] = None
        self.cleaned_df: Optional[pd.DataFrame] = None
        self.data_report: Dict = {}

    def get_clean_dataframe(self) -> pd.DataFrame:
        """Run the full pipeline and return a canonical DataFrame."""
        if self.source == "csv":
            return self._ingest_csv()
        elif self.source in ("coinbase", "kraken"):
            return self._ingest_exchange()
        elif self.source == "yfinance":
            return self._ingest_yfinance()
        else:
            raise ValueError(f"Unknown source '{self.source}'. Use one of {_VALID_SOURCES}.")

    # ── CSV path ──────────────────────────────────────────
    def _ingest_csv(self) -> pd.DataFrame:
        if not self.filepath:
            raise ValueError("filepath is required for CSV source.")

        csv_ing = CSVIngestor(self.filepath, mad_threshold=self.mad_threshold)
        self.cleaned_df = csv_ing.ingest()
        self.raw_df = csv_ing.raw_df
        self.data_report = csv_ing.data_report

        self._enforce_schema()
        return self.cleaned_df

    # ── Exchange path (Coinbase / Kraken) ─────────────────
    def _ingest_exchange(self) -> pd.DataFrame:
        if not self.symbol or not self.interval:
            raise ValueError("symbol and interval are required for exchange sources.")

        if self.source == "coinbase":
            streamer = CoinbaseDataStreamer()
        else:
            streamer = KrakenDataStreamer()

        df = streamer.fetch_klines(
            symbol=self.symbol,
            interval=self.interval,
            start=self.start or "2024-01-01",
            end=self.end,
        )

        if df.empty:
            logger.warning("No candles returned for %s %s (%s → %s). "
                           "The exchange may not have data for this range.",
                           self.symbol, self.interval, self.start, self.end)
            self.raw_df = df
            self.cleaned_df = df
            self.data_report = {
                "source": self.source, "symbol": self.symbol,
                "interval": self.interval, "initial_rows": 0,
                "final_rows": 0, "rows_removed_pct": 0.0,
                "timestamp_start": None, "timestamp_end": None,
            }
            return self.cleaned_df

        self.raw_df = df.copy()
        self.cleaned_df = df

        self.data_report = {
            "source": self.source,
            "symbol": self.symbol,
            "interval": self.interval,
            "initial_rows": len(df),
            "final_rows": len(df),
            "rows_removed_pct": 0.0,
            "timestamp_start": str(df["timestamp"].iloc[0]) if len(df) else None,
            "timestamp_end": str(df["timestamp"].iloc[-1]) if len(df) else None,
        }

        self._enforce_schema()
        return self.cleaned_df

    # ── YFinance path (stocks / ETFs) ─────────────────
    def _ingest_yfinance(self) -> pd.DataFrame:
        if not self.symbol:
            raise ValueError("symbol is required for yfinance source.")

        streamer = YFinanceStreamer()
        df = streamer.fetch_klines(
            symbol=self.symbol,
            interval=self.interval or "1d",
            start=self.start or "2024-01-01",
            end=self.end,
        )

        if df.empty:
            logger.warning("No data returned for %s.", self.symbol)
            self.raw_df = df
            self.cleaned_df = df
            self.data_report = {
                "source": "yfinance", "symbol": self.symbol,
                "interval": self.interval, "initial_rows": 0,
                "final_rows": 0, "rows_removed_pct": 0.0,
            }
            return self.cleaned_df

        self.raw_df = df.copy()
        self.cleaned_df = df
        self.data_report = {
            "source": "yfinance",
            "symbol": self.symbol,
            "interval": self.interval,
            "initial_rows": len(df),
            "final_rows": len(df),
            "rows_removed_pct": 0.0,
            "timestamp_start": str(df["timestamp"].iloc[0]) if len(df) else None,
            "timestamp_end": str(df["timestamp"].iloc[-1]) if len(df) else None,
        }

        self._enforce_schema()
        return self.cleaned_df

    # ── schema enforcement ────────────────────────────────
    def _enforce_schema(self):
        """Validate that cleaned_df conforms to the canonical schema."""
        df = self.cleaned_df
        missing = [c for c in _REQUIRED_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"Canonical schema violation — missing columns: {missing}")

        # Ensure correct dtypes
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Ensure sorted, deduplicated, reset index
        df.sort_values("timestamp", inplace=True)
        df.drop_duplicates(subset=["timestamp"], keep="last", inplace=True)
        df.reset_index(drop=True, inplace=True)

        # Final NaN check on critical columns
        df.dropna(subset=["close"], inplace=True)

        self.cleaned_df = df
        logger.info("Schema enforced. Final shape: %s", df.shape)
