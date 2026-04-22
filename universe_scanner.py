"""
universe_scanner.py -- Scan Exchanges for Tradable Assets
==========================================================
Scans Coinbase, Kraken, and Yahoo Finance for all available assets.
Filters by liquidity, volume, and basic tradability criteria.

Usage:
    scanner = UniverseScanner()
    crypto_df = scanner.scan_crypto()
    stock_df = scanner.scan_stocks(universe="sp500")
    full_df = scanner.scan_all()
"""

import logging
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)


class UniverseScanner:
    """Scans exchanges and stock markets for tradable assets."""

    def __init__(self):
        self._yf_streamer = None

    # ─────────────────────────────────────────────────────
    #  CRYPTO SCANNING
    # ─────────────────────────────────────────────────────

    def scan_crypto_coinbase(self) -> pd.DataFrame:
        """Get all available Coinbase trading pairs with volume/price data."""
        try:
            # Get all products
            resp = requests.get(
                "https://api.exchange.coinbase.com/products",
                timeout=15
            )
            resp.raise_for_status()
            products = resp.json()

            rows = []
            for p in products:
                # Only USD pairs
                if not p.get("quote_currency") == "USD":
                    continue
                if p.get("status") != "online":
                    continue

                symbol = p.get("id", "")
                base = p.get("base_currency", "")

                rows.append({
                    "symbol": symbol,
                    "display_name": f"{base}",
                    "source": "coinbase",
                    "asset_type": "crypto",
                    "base_currency": base,
                    "quote_currency": "USD",
                    "min_order_size": float(p.get("base_min_size", 0)),
                })

            df = pd.DataFrame(rows)
            logger.info("Coinbase: found %d USD pairs.", len(df))

            # Fetch 24h stats for volume data
            if not df.empty:
                df = self._fetch_coinbase_stats(df)

            return df

        except Exception as e:
            logger.error("Coinbase scan failed: %s", e)
            return pd.DataFrame()

    def _fetch_coinbase_stats(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fetch 24h stats (volume, price) for Coinbase products."""
        volumes = []
        prices = []

        for _, row in df.iterrows():
            try:
                resp = requests.get(
                    f"https://api.exchange.coinbase.com/products/{row['symbol']}/stats",
                    timeout=10,
                )
                if resp.status_code == 200:
                    stats = resp.json()
                    volumes.append(float(stats.get("volume", 0)))
                    prices.append(float(stats.get("last", 0)))
                else:
                    volumes.append(0)
                    prices.append(0)
                time.sleep(0.15)  # Rate limiting
            except Exception:
                volumes.append(0)
                prices.append(0)

        df["volume_24h"] = volumes
        df["price"] = prices
        df["volume_usd_24h"] = df["volume_24h"] * df["price"]

        return df

    def scan_crypto_kraken(self) -> pd.DataFrame:
        """Get available Kraken trading pairs."""
        try:
            resp = requests.get(
                "https://api.kraken.com/0/public/AssetPairs",
                timeout=15,
            )
            resp.raise_for_status()
            data = resp.json()

            if data.get("error"):
                logger.error("Kraken error: %s", data["error"])
                return pd.DataFrame()

            pairs = data.get("result", {})
            rows = []

            for pair_name, pair_info in pairs.items():
                quote = pair_info.get("quote", "")
                # Only USD pairs
                if "USD" not in quote and "ZUSD" not in quote:
                    continue

                base = pair_info.get("base", "")
                rows.append({
                    "symbol": pair_name,
                    "display_name": base,
                    "source": "kraken",
                    "asset_type": "crypto",
                    "base_currency": base,
                    "quote_currency": "USD",
                    "volume_24h": 0,
                    "price": 0,
                    "volume_usd_24h": 0,
                })

            df = pd.DataFrame(rows)
            logger.info("Kraken: found %d USD pairs.", len(df))
            return df

        except Exception as e:
            logger.error("Kraken scan failed: %s", e)
            return pd.DataFrame()

    def scan_crypto(self, source: str = "coinbase") -> pd.DataFrame:
        """Scan crypto pairs from a specific exchange or both."""
        if source == "coinbase":
            return self.scan_crypto_coinbase()
        elif source == "kraken":
            return self.scan_crypto_kraken()
        elif source == "all":
            cb = self.scan_crypto_coinbase()
            kr = self.scan_crypto_kraken()
            return pd.concat([cb, kr], ignore_index=True)
        else:
            raise ValueError(f"Unknown crypto source: {source}")

    # ─────────────────────────────────────────────────────
    #  STOCK SCANNING
    # ─────────────────────────────────────────────────────

    def scan_stocks(
        self,
        universe: str = "sp500",
        min_market_cap: float = 1e9,
        min_avg_volume: float = 5e5,
    ) -> pd.DataFrame:
        """Scan stocks by universe.

        Parameters
        ----------
        universe : 'sp500', 'nasdaq100', 'custom'
        min_market_cap : Minimum market cap in USD
        min_avg_volume : Minimum average daily volume
        """
        from yfinance_streamer import YFinanceStreamer
        self._yf_streamer = YFinanceStreamer()

        # Get ticker list
        if universe == "sp500":
            tickers = self._yf_streamer.get_sp500_tickers()
        elif universe == "nasdaq100":
            tickers = self._get_nasdaq100()
        else:
            tickers = self._get_default_stocks()

        logger.info("Scanning %d stock tickers from '%s' universe...", len(tickers), universe)

        rows = []
        for i, ticker in enumerate(tickers):
            try:
                info = self._yf_streamer.get_info(ticker)
                market_cap = info.get("market_cap", 0) or 0
                avg_vol = info.get("avg_volume", 0) or 0

                if market_cap >= min_market_cap and avg_vol >= min_avg_volume:
                    rows.append({
                        "symbol": ticker,
                        "display_name": info.get("name", ticker),
                        "source": "yfinance",
                        "asset_type": "stock",
                        "sector": info.get("sector", "Unknown"),
                        "market_cap": market_cap,
                        "avg_volume": avg_vol,
                        "beta": info.get("beta", 1.0),
                        "pe_ratio": info.get("pe_ratio", 0),
                    })

                if (i + 1) % 20 == 0:
                    logger.info("  Scanned %d / %d tickers...", i + 1, len(tickers))
                time.sleep(0.3)  # Rate limiting

            except Exception as e:
                logger.debug("Skip %s: %s", ticker, e)
                continue

        df = pd.DataFrame(rows)
        logger.info("Stocks: %d passed filters. (mcap > $%.0fB, vol > %.0fK)",
                     len(df), min_market_cap / 1e9, min_avg_volume / 1e3)
        return df

    def scan_etfs(self) -> pd.DataFrame:
        """Scan major ETFs for sector rotation."""
        etf_list = [
            ("SPY", "S&P 500", "broad_market"),
            ("QQQ", "NASDAQ 100", "tech"),
            ("IWM", "Russell 2000", "small_cap"),
            ("DIA", "Dow Jones", "broad_market"),
            ("GLD", "Gold", "commodities"),
            ("SLV", "Silver", "commodities"),
            ("TLT", "20Y Treasury", "bonds"),
            ("IEF", "7-10Y Treasury", "bonds"),
            ("XLE", "Energy Sector", "energy"),
            ("XLF", "Financial Sector", "finance"),
            ("XLK", "Technology Sector", "tech"),
            ("XLV", "Healthcare Sector", "healthcare"),
            ("XLI", "Industrial Sector", "industrials"),
            ("XLP", "Consumer Staples", "consumer"),
            ("XLY", "Consumer Discretionary", "consumer"),
            ("XLU", "Utilities", "utilities"),
            ("VNQ", "Real Estate", "real_estate"),
            ("EEM", "Emerging Markets", "international"),
            ("EFA", "EAFE", "international"),
        ]

        rows = []
        for symbol, name, sector in etf_list:
            rows.append({
                "symbol": symbol,
                "display_name": name,
                "source": "yfinance",
                "asset_type": "etf",
                "sector": sector,
            })

        return pd.DataFrame(rows)

    # ─────────────────────────────────────────────────────
    #  FULL UNIVERSE SCAN
    # ─────────────────────────────────────────────────────

    def scan_all(
        self,
        crypto_source: str = "coinbase",
        stock_universe: str = "sp500",
        include_etfs: bool = True,
    ) -> pd.DataFrame:
        """Scan all asset classes."""
        frames = []

        logger.info("Scanning crypto (%s)...", crypto_source)
        crypto = self.scan_crypto(crypto_source)
        if not crypto.empty:
            frames.append(crypto)

        logger.info("Scanning stocks (%s)...", stock_universe)
        stocks = self.scan_stocks(stock_universe)
        if not stocks.empty:
            frames.append(stocks)

        if include_etfs:
            logger.info("Scanning ETFs...")
            etfs = self.scan_etfs()
            if not etfs.empty:
                frames.append(etfs)

        if frames:
            combined = pd.concat(frames, ignore_index=True)
            logger.info("Total universe: %d assets.", len(combined))
            return combined

        return pd.DataFrame()

    # ─────────────────────────────────────────────────────
    #  HELPERS
    # ─────────────────────────────────────────────────────

    def _get_nasdaq100(self) -> List[str]:
        """Get NASDAQ 100 tickers."""
        try:
            tables = pd.read_html(
                "https://en.wikipedia.org/wiki/Nasdaq-100"
            )
            for t in tables:
                if "Ticker" in t.columns:
                    return t["Ticker"].tolist()
        except Exception:
            pass
        return [
            "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA",
            "AVGO", "COST", "NFLX", "AMD", "ADBE", "PEP", "CSCO",
            "INTC", "QCOM", "INTU", "AMAT", "ISRG", "TXN",
        ]

    def _get_default_stocks(self) -> List[str]:
        """Fallback stock list."""
        return [
            "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA",
            "JPM", "V", "UNH", "XOM", "JNJ", "PG", "MA",
        ]
