"""
Yahoo Finance Data Streamer — Stocks & ETFs
=============================================
Fetches historical OHLCV data for stocks, ETFs, and indices using yfinance.
Same interface as CoinbaseDataStreamer and KrakenDataStreamer.

No API key required (uses Yahoo Finance public data via scraping).

Usage:
    streamer = YFinanceStreamer()
    df = streamer.fetch_klines("AAPL", "1h", "2024-01-01", "2024-06-01")
    df = streamer.fetch_klines("SPY", "1d", "2020-01-01")
"""

import logging
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# yfinance interval mapping
_INTERVAL_MAP: Dict[str, str] = {
    "1m": "1m",
    "2m": "2m",
    "5m": "5m",
    "15m": "15m",
    "30m": "30m",
    "1h": "1h",
    "1d": "1d",
    "1w": "1wk",
    "1mo": "1mo",
}

VALID_INTERVALS = set(_INTERVAL_MAP.keys())
_MAX_RETRIES = 3
_RETRY_SLEEP = 2.0


class YFinanceStreamer:
    """Fetches stock/ETF data via yfinance (public, no API key)."""

    def __init__(self):
        self._yf = None

    def _ensure_yfinance(self):
        """Lazy import yfinance."""
        if self._yf is None:
            try:
                import yfinance as yf
                self._yf = yf
            except ImportError:
                raise ImportError(
                    "yfinance is required for stock data. "
                    "Install with: pip install yfinance"
                )

    def fetch_klines(
        self,
        symbol: str,
        interval: str = "1d",
        start: str = "2024-01-01",
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Download historical OHLCV data for a stock/ETF.

        Parameters
        ----------
        symbol : str      e.g. "AAPL", "SPY", "NVDA"
        interval : str    e.g. "1h", "1d"
        start : str       ISO date like "2024-01-01"
        end : str | None  ISO date like "2024-06-01"; defaults to today

        Returns
        -------
        DataFrame with columns: timestamp, open, high, low, close, volume
        """
        self._ensure_yfinance()

        if interval not in VALID_INTERVALS:
            raise ValueError(
                f"Invalid interval '{interval}'. Choose from {VALID_INTERVALS}."
            )

        yf_interval = _INTERVAL_MAP[interval]
        logger.info("Fetching %s %s data from %s to %s …", symbol, interval, start, end or "now")

        for attempt in range(_MAX_RETRIES):
            try:
                ticker = self._yf.Ticker(symbol)
                df = ticker.history(
                    start=start,
                    end=end,
                    interval=yf_interval,
                    auto_adjust=True,
                )

                if df.empty:
                    logger.warning("No data returned for %s. Retrying...", symbol)
                    time.sleep(_RETRY_SLEEP)
                    continue

                # Normalize to canonical schema
                df = df.reset_index()

                # Handle different index column names
                if "Datetime" in df.columns:
                    df.rename(columns={"Datetime": "timestamp"}, inplace=True)
                elif "Date" in df.columns:
                    df.rename(columns={"Date": "timestamp"}, inplace=True)

                # Normalize column names to lowercase
                df.columns = [c.lower() for c in df.columns]

                # Ensure timestamp is datetime with UTC
                df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

                # Keep only canonical columns
                canonical = ["timestamp", "open", "high", "low", "close", "volume"]
                available = [c for c in canonical if c in df.columns]
                df = df[available].copy()

                # Sort and deduplicate
                df.sort_values("timestamp", inplace=True)
                df.drop_duplicates(subset=["timestamp"], keep="last", inplace=True)
                df.reset_index(drop=True, inplace=True)

                logger.info("Fetched %d candles for %s.", len(df), symbol)
                return df

            except Exception as e:
                wait = _RETRY_SLEEP * (2 ** attempt)
                logger.warning(
                    "Error fetching %s (attempt %d/%d): %s. Retrying in %.1fs...",
                    symbol, attempt + 1, _MAX_RETRIES, e, wait
                )
                time.sleep(wait)

        logger.error("Failed to fetch %s after %d retries.", symbol, _MAX_RETRIES)
        return pd.DataFrame()

    def fetch_multiple(
        self,
        symbols: List[str],
        interval: str = "1d",
        start: str = "2024-01-01",
        end: Optional[str] = None,
    ) -> Dict[str, pd.DataFrame]:
        """
        Fetch data for multiple symbols.

        Returns
        -------
        Dict mapping symbol → DataFrame
        """
        self._ensure_yfinance()
        result = {}

        for symbol in symbols:
            df = self.fetch_klines(symbol, interval, start, end)
            if not df.empty:
                result[symbol] = df
            time.sleep(0.5)  # Rate limiting

        logger.info("Fetched data for %d / %d symbols.", len(result), len(symbols))
        return result

    def get_info(self, symbol: str) -> Dict:
        """Get basic info for a symbol (market cap, sector, etc.)."""
        self._ensure_yfinance()
        try:
            ticker = self._yf.Ticker(symbol)
            info = ticker.info
            return {
                "symbol": symbol,
                "name": info.get("shortName", symbol),
                "sector": info.get("sector", "Unknown"),
                "market_cap": info.get("marketCap", 0),
                "avg_volume": info.get("averageVolume", 0),
                "beta": info.get("beta", 1.0),
                "pe_ratio": info.get("trailingPE", 0),
                "dividend_yield": info.get("dividendYield", 0),
            }
        except Exception as e:
            logger.warning("Could not fetch info for %s: %s", symbol, e)
            return {"symbol": symbol}

    def get_sp500_tickers(self) -> List[str]:
        """Get a list of current S&P 500 tickers."""
        try:
            # Use Wikipedia table as source
            table = pd.read_html(
                "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
            )
            if table and len(table) > 0:
                tickers = table[0]["Symbol"].tolist()
                # Clean up tickers (some have dots that need replacing)
                tickers = [t.replace(".", "-") for t in tickers]
                return tickers
        except Exception as e:
            logger.warning("Could not fetch S&P 500 list: %s. Using default.", e)

        # Fallback: major stocks
        return [
            "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA",
            "BRK-B", "JPM", "V", "UNH", "XOM", "JNJ", "PG", "MA",
            "HD", "CVX", "LLY", "MRK", "ABBV", "PEP", "KO", "COST",
            "AVGO", "WMT", "MCD", "CRM", "TMO", "ACN", "CSCO",
        ]
