"""
Coinbase Data Streamer — Public REST + WebSocket
=================================================
Fetches historical candles and streams live market data from Coinbase Exchange
using only **public endpoints** (no API keys required).

REST  : https://api.exchange.coinbase.com/products/{product_id}/candles
WS    : wss://ws-feed.exchange.coinbase.com
"""

import json
import time
import logging
import threading
from datetime import datetime, timezone, timedelta
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

_BASE_REST = "https://api.exchange.coinbase.com"
_BASE_WS = "wss://ws-feed.exchange.coinbase.com"

# Coinbase granularity is in seconds
_INTERVAL_MAP: Dict[str, int] = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "1h": 3600,
    "6h": 21600,
    "1d": 86400,
}

VALID_INTERVALS = set(_INTERVAL_MAP.keys())

_MAX_CANDLES_PER_REQUEST = 300
_MAX_RETRIES = 5
_RETRY_BASE_SLEEP = 1.0


def _row_to_dict(row: list) -> dict:
    """Convert a single Coinbase candle array to a canonical dict.

    Coinbase returns: [timestamp, low, high, open, close, volume]
    """
    return {
        "timestamp": pd.Timestamp(int(row[0]), unit="s", tz="UTC"),
        "open": float(row[3]),
        "high": float(row[2]),
        "low": float(row[1]),
        "close": float(row[4]),
        "volume": float(row[5]),
    }


class CoinbaseDataStreamer:
    """Fetches and streams Coinbase Exchange market data (public, no keys)."""

    def __init__(self):
        self.live_buffer: pd.DataFrame = pd.DataFrame()
        self._ws_thread: Optional[threading.Thread] = None
        self._ws_running = False

    # ──────────────────────────────────────────────────────
    # REST — historical candles
    # ──────────────────────────────────────────────────────
    def fetch_klines(
        self,
        symbol: str,
        interval: str,
        start: str,
        end: Optional[str] = None,
        limit_per_request: int = _MAX_CANDLES_PER_REQUEST,
    ) -> pd.DataFrame:
        """
        Download historical candles via REST.

        Parameters
        ----------
        symbol : str      e.g. "BTC-USD"
        interval : str    e.g. "1m", "1h", "1d"
        start : str       ISO date like "2024-01-01"
        end : str | None  ISO date like "2024-02-01"; defaults to now
        """
        if interval not in VALID_INTERVALS:
            raise ValueError(f"Invalid interval '{interval}'. Choose from {VALID_INTERVALS}.")

        granularity = _INTERVAL_MAP[interval]
        start_dt = pd.Timestamp(start, tz="UTC")
        end_dt = pd.Timestamp(end, tz="UTC") if end else pd.Timestamp.now(tz="UTC")

        all_rows: List[dict] = []
        cursor = start_dt

        logger.info("Fetching %s %s candles from %s to %s …", symbol, interval, start, end or "now")

        while cursor < end_dt:
            # Each request can cover at most limit_per_request * granularity seconds
            chunk_end = min(cursor + timedelta(seconds=granularity * limit_per_request), end_dt)

            params = {
                "start": cursor.isoformat(),
                "end": chunk_end.isoformat(),
                "granularity": granularity,
            }

            data = self._request_with_retry(
                f"{_BASE_REST}/products/{symbol}/candles", params
            )

            if data is None or len(data) == 0:
                # No more data; advance cursor past chunk to avoid infinite loop
                cursor = chunk_end
                continue

            for row in data:
                all_rows.append(_row_to_dict(row))

            # Coinbase returns newest-first; use the oldest timestamp to set cursor
            oldest_ts = min(int(r[0]) for r in data)
            newest_ts = max(int(r[0]) for r in data)
            cursor = pd.Timestamp(newest_ts, unit="s", tz="UTC") + timedelta(seconds=granularity)

            # Polite rate limiting
            time.sleep(0.25)

        df = pd.DataFrame(all_rows)
        if not df.empty:
            df.sort_values("timestamp", inplace=True)
            df.drop_duplicates(subset=["timestamp"], keep="last", inplace=True)
            df.reset_index(drop=True, inplace=True)

        logger.info("Fetched %d candles.", len(df))
        return df

    # ──────────────────────────────────────────────────────
    # REST helper with retry / rate-limit handling
    # ──────────────────────────────────────────────────────
    @staticmethod
    def _request_with_retry(url: str, params: dict) -> Optional[list]:
        """GET with exponential backoff on rate-limit (429) or server errors."""
        for attempt in range(_MAX_RETRIES):
            try:
                resp = requests.get(url, params=params, timeout=15)
                if resp.status_code == 429:
                    wait = _RETRY_BASE_SLEEP * (2 ** attempt)
                    logger.warning("Rate limited (429). Retrying in %.1fs …", wait)
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                return resp.json()
            except requests.RequestException as exc:
                wait = _RETRY_BASE_SLEEP * (2 ** attempt)
                logger.warning("Request error (%s). Retrying in %.1fs …", exc, wait)
                time.sleep(wait)
        logger.error("Failed after %d retries for %s", _MAX_RETRIES, url)
        return None

    # ──────────────────────────────────────────────────────
    # WebSocket — live streaming
    # ──────────────────────────────────────────────────────
    def stream_live_klines(
        self,
        symbol: str,
        interval: str,
        callback: Callable[[pd.DataFrame], None],
        buffer_size: int = 500,
    ):
        """
        Start a background thread that streams live candles via WebSocket.

        Uses the Coinbase 'ticker' channel and aggregates ticks into candles
        of the requested interval. Every time a candle closes,
        `callback(rolling_buffer_df)` is called.
        """
        try:
            import websocket
        except ImportError:
            raise ImportError("websocket-client is required for live streaming. "
                              "Install with: pip install websocket-client")

        if interval not in VALID_INTERVALS:
            raise ValueError(f"Invalid interval '{interval}'. Choose from {VALID_INTERVALS}.")

        granularity = _INTERVAL_MAP[interval]
        self._ws_running = True
        self.live_buffer = pd.DataFrame()

        # Running candle state
        candle: Dict = {}

        def _start_new_candle(price: float, volume: float, ts: datetime):
            nonlocal candle
            candle = {
                "open": price,
                "high": price,
                "low": price,
                "close": price,
                "volume": volume,
                "start_ts": ts,
            }

        def _on_message(ws, message):
            nonlocal candle
            data = json.loads(message)
            if data.get("type") != "ticker":
                return

            price = float(data["price"])
            vol = float(data.get("last_size", 0))
            ts = pd.Timestamp(data["time"])

            if not candle:
                _start_new_candle(price, vol, ts)
                return

            elapsed = (ts - candle["start_ts"]).total_seconds()

            if elapsed >= granularity:
                # Close previous candle and emit
                row = {
                    "timestamp": candle["start_ts"],
                    "open": candle["open"],
                    "high": candle["high"],
                    "low": candle["low"],
                    "close": candle["close"],
                    "volume": candle["volume"],
                }
                new_row = pd.DataFrame([row])
                self.live_buffer = pd.concat([self.live_buffer, new_row], ignore_index=True)
                if len(self.live_buffer) > buffer_size:
                    self.live_buffer = self.live_buffer.iloc[-buffer_size:].reset_index(drop=True)

                logger.info("Live candle: %s close=%.2f vol=%.4f",
                            row["timestamp"], row["close"], row["volume"])
                callback(self.live_buffer)

                _start_new_candle(price, vol, ts)
            else:
                # Update running candle
                candle["high"] = max(candle["high"], price)
                candle["low"] = min(candle["low"], price)
                candle["close"] = price
                candle["volume"] += vol

        def _on_error(ws, error):
            logger.error("WebSocket error: %s", error)

        def _on_close(ws, close_status_code, close_msg):
            logger.info("WebSocket closed.")
            self._ws_running = False

        def _on_open(ws):
            logger.info("WebSocket connected: %s", _BASE_WS)
            subscribe_msg = json.dumps({
                "type": "subscribe",
                "product_ids": [symbol],
                "channels": ["ticker"],
            })
            ws.send(subscribe_msg)

        def _run():
            ws = websocket.WebSocketApp(
                _BASE_WS,
                on_message=_on_message,
                on_error=_on_error,
                on_close=_on_close,
                on_open=_on_open,
            )
            ws.run_forever()

        self._ws_thread = threading.Thread(target=_run, daemon=True)
        self._ws_thread.start()
        logger.info("Live stream started in background thread for %s %s", symbol, interval)

    def stop_stream(self):
        """Signal the streaming thread to stop."""
        self._ws_running = False
        logger.info("Stream stop requested.")
