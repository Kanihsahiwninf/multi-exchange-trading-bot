"""
Kraken Data Streamer — Public REST + WebSocket
===============================================
Fetches historical OHLC candles and streams live market data from Kraken
using only **public endpoints** (no API keys required).

REST  : https://api.kraken.com/0/public/OHLC
WS    : wss://ws.kraken.com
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

_BASE_REST = "https://api.kraken.com/0/public/OHLC"
_BASE_WS = "wss://ws.kraken.com"

# Kraken interval is in minutes
_INTERVAL_MAP: Dict[str, int] = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "4h": 240,
    "1d": 1440,
    "1w": 10080,
}

VALID_INTERVALS = set(_INTERVAL_MAP.keys())

_MAX_RETRIES = 5
_RETRY_BASE_SLEEP = 1.0


def _row_to_dict(row: list) -> dict:
    """Convert a single Kraken OHLC array to a canonical dict.

    Kraken returns: [timestamp, open, high, low, close, vwap, volume, count]
    """
    return {
        "timestamp": pd.Timestamp(int(row[0]), unit="s", tz="UTC"),
        "open": float(row[1]),
        "high": float(row[2]),
        "low": float(row[3]),
        "close": float(row[4]),
        "volume": float(row[6]),
    }


class KrakenDataStreamer:
    """Fetches and streams Kraken market data (public, no keys)."""

    def __init__(self):
        self.live_buffer: pd.DataFrame = pd.DataFrame()
        self._ws_thread: Optional[threading.Thread] = None
        self._ws_running = False

    # ──────────────────────────────────────────────────────
    # REST — historical OHLC
    # ──────────────────────────────────────────────────────
    def fetch_klines(
        self,
        symbol: str,
        interval: str,
        start: str,
        end: Optional[str] = None,
        limit_per_request: int = 720,
    ) -> pd.DataFrame:
        """
        Download historical OHLC candles via REST.

        Parameters
        ----------
        symbol : str      e.g. "XBTUSD"
        interval : str    e.g. "1m", "1h", "1d"
        start : str       ISO date like "2024-01-01"
        end : str | None  ISO date like "2024-02-01"; defaults to now
        """
        if interval not in VALID_INTERVALS:
            raise ValueError(f"Invalid interval '{interval}'. Choose from {VALID_INTERVALS}.")

        kraken_interval = _INTERVAL_MAP[interval]
        start_ts = int(pd.Timestamp(start, tz="UTC").timestamp())
        end_ts = int(pd.Timestamp(end, tz="UTC").timestamp()) if end else int(time.time())

        all_rows: List[dict] = []
        cursor = start_ts

        logger.info("Fetching %s %s OHLC from %s to %s …", symbol, interval, start, end or "now")

        while cursor < end_ts:
            params = {
                "pair": symbol,
                "interval": kraken_interval,
                "since": cursor,
            }

            data = self._request_with_retry(_BASE_REST, params)

            if data is None:
                break

            # Kraken wraps result: {"error":[], "result":{"PAIR":[[...]], "last": N}}
            if data.get("error"):
                logger.error("Kraken API error: %s", data["error"])
                break

            result = data.get("result", {})
            # The pair key name can vary (e.g. "XXBTZUSD"), so grab the first non-"last" key
            pair_key = [k for k in result if k != "last"]
            if not pair_key:
                break

            candles = result[pair_key[0]]
            if not candles:
                break

            for row in candles:
                ts_val = int(row[0])
                if ts_val >= end_ts:
                    break
                all_rows.append(_row_to_dict(row))

            # Advance cursor using the "last" field from Kraken
            last = int(result.get("last", 0))
            if last <= cursor:
                break  # no progress, avoid infinite loop
            cursor = last

            # Polite rate limiting — Kraken allows ~15 calls/min for public
            time.sleep(1.0)

        df = pd.DataFrame(all_rows)
        if not df.empty:
            # Filter to requested range
            end_dt = pd.Timestamp(end, tz="UTC") if end else pd.Timestamp.now(tz="UTC")
            df = df[df["timestamp"] < end_dt]
            df.sort_values("timestamp", inplace=True)
            df.drop_duplicates(subset=["timestamp"], keep="last", inplace=True)
            df.reset_index(drop=True, inplace=True)

        logger.info("Fetched %d candles.", len(df))
        return df

    # ──────────────────────────────────────────────────────
    # REST helper with retry / rate-limit handling
    # ──────────────────────────────────────────────────────
    @staticmethod
    def _request_with_retry(url: str, params: dict) -> Optional[dict]:
        """GET with exponential backoff on rate-limit or server errors."""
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
        Start a background thread that streams live OHLC via WebSocket.

        Uses Kraken's native `ohlc` subscription which pushes partial
        candle updates. We emit to callback when the candle end-time changes
        (meaning the previous candle is complete).
        """
        try:
            import websocket
        except ImportError:
            raise ImportError("websocket-client is required for live streaming. "
                              "Install with: pip install websocket-client")

        if interval not in VALID_INTERVALS:
            raise ValueError(f"Invalid interval '{interval}'. Choose from {VALID_INTERVALS}.")

        kraken_interval = _INTERVAL_MAP[interval]
        self._ws_running = True
        self.live_buffer = pd.DataFrame()

        last_candle_end: Optional[str] = None

        def _on_message(ws, message):
            nonlocal last_candle_end
            data = json.loads(message)

            # Kraken WS sends arrays for data, dicts for status/subscription events
            if isinstance(data, dict):
                # Heartbeat, systemStatus, subscriptionStatus — ignore
                return

            if not isinstance(data, list) or len(data) < 4:
                return

            # data format: [channelID, [candle_data...], "ohlc-N", "pair"]
            candle_data = data[1]
            if not isinstance(candle_data, list) or len(candle_data) < 8:
                return

            # candle_data: [time, etime, open, high, low, close, vwap, volume, count]
            candle_start = candle_data[0]
            candle_end = candle_data[1]
            o = float(candle_data[2])
            h = float(candle_data[3])
            l = float(candle_data[4])
            c = float(candle_data[5])
            vol = float(candle_data[7])

            # When candle_end changes, the previous candle has closed
            if last_candle_end is not None and candle_end != last_candle_end:
                # Emit the *previous* candle (which is now complete)
                # Note: we already stored the latest state before the end changed
                pass  # The row was already emitted below on update

            # Always keep a running row; emit when the end time shifts
            if last_candle_end is not None and candle_end != last_candle_end:
                # Previous candle closed — build row from previous state stored in buffer
                # Actually: the current message is the FIRST tick of the NEW candle.
                # The previous candle was the one we've been updating. Emit it now.
                if not self.live_buffer.empty:
                    logger.info("Live candle closed: %s close=%.2f vol=%.4f",
                                self.live_buffer.iloc[-1]["timestamp"],
                                self.live_buffer.iloc[-1]["close"],
                                self.live_buffer.iloc[-1]["volume"])
                    callback(self.live_buffer)

            # Build / update the running candle row
            row = {
                "timestamp": pd.Timestamp(float(candle_start), unit="s", tz="UTC"),
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": vol,
            }

            if last_candle_end is not None and candle_end != last_candle_end:
                # Append a new row for the new candle
                new_row = pd.DataFrame([row])
                self.live_buffer = pd.concat([self.live_buffer, new_row], ignore_index=True)
            elif self.live_buffer.empty:
                self.live_buffer = pd.DataFrame([row])
            else:
                # Update the last row in-place
                idx = self.live_buffer.index[-1]
                for k, v in row.items():
                    self.live_buffer.at[idx, k] = v

            # Trim buffer
            if len(self.live_buffer) > buffer_size:
                self.live_buffer = self.live_buffer.iloc[-buffer_size:].reset_index(drop=True)

            last_candle_end = candle_end

        def _on_error(ws, error):
            logger.error("WebSocket error: %s", error)

        def _on_close(ws, close_status_code, close_msg):
            logger.info("WebSocket closed.")
            self._ws_running = False

        def _on_open(ws):
            logger.info("WebSocket connected: %s", _BASE_WS)
            subscribe_msg = json.dumps({
                "event": "subscribe",
                "pair": [symbol],
                "subscription": {"name": "ohlc", "interval": kraken_interval},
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
