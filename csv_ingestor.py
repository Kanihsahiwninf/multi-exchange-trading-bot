"""
CSV Ingestion Pipeline — Industrial-Grade Data Cleaning
========================================================
Accepts arbitrarily messy CSV files and produces a canonical OHLCV DataFrame.

Cleaning stages:
  1. Fuzzy column-name matching
  2. Timestamp auto-detection (unix s / ms / ISO-8601 / string)
  3. Numeric coercion (strip $, commas, spaces)
  4. Corruption removal (close ≤ 0, high < low)
  5. MAD-based outlier filtering on returns
  6. Automatic timeframe detection + resampling
  7. Data-quality report generation
"""

import re
import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ─────────────────────────────────────────────────────────
# Fuzzy column-name lookup tables
# ─────────────────────────────────────────────────────────
_COLUMN_PATTERNS: Dict[str, List[str]] = {
    "timestamp": ["timestamp", "time", "date", "datetime", "date_time", "ts", "period"],
    "open":      ["open", "opening", "open_price", "openprice", "o"],
    "high":      ["high", "highest", "high_price", "highprice", "h", "max_price"],
    "low":       ["low", "lowest", "low_price", "lowprice", "l", "min_price"],
    "close":     ["close", "closing", "close_price", "closeprice", "adj close",
                  "adj_close", "adjusted_close", "price", "last", "c"],
    "volume":    ["volume", "vol", "qty", "quantity", "amount", "base_volume",
                  "volume_btc", "volume btc", "trading_volume"],
}

# Known timeframes mapped to their pandas offset aliases
_TIMEFRAME_MAP = {
    pd.Timedelta(minutes=1):   "1min",
    pd.Timedelta(minutes=5):   "5min",
    pd.Timedelta(minutes=15):  "15min",
    pd.Timedelta(hours=1):     "1h",
    pd.Timedelta(hours=4):     "4h",
    pd.Timedelta(days=1):      "1D",
}


class CSVIngestor:
    """Reads a CSV file, cleans it, and returns a canonical OHLCV DataFrame."""

    def __init__(self, filepath: str, mad_threshold: float = 12.0):
        self.filepath = filepath
        self.mad_threshold = mad_threshold
        self.raw_df: Optional[pd.DataFrame] = None
        self.cleaned_df: Optional[pd.DataFrame] = None
        self.data_report: Dict = {}
        self._warnings: List[str] = []

    # ── public entry point ────────────────────────────────
    def ingest(self) -> pd.DataFrame:
        """Run the full cleaning pipeline and return canonical DataFrame."""
        self._load_raw()
        self._map_columns()
        self._parse_timestamps()
        self._coerce_numerics()
        self._fill_missing_ohlc()
        self._remove_corrupted_rows()
        self._remove_outliers()
        self._sort_and_dedup()
        self._detect_and_resample()
        self._final_cleanup()
        self._build_report()
        return self.cleaned_df

    # ── stage 0: load ─────────────────────────────────────
    def _load_raw(self):
        logger.info("Loading CSV: %s", self.filepath)
        self.raw_df = pd.read_csv(self.filepath, low_memory=False)
        self._initial_rows = len(self.raw_df)
        self.cleaned_df = self.raw_df.copy()
        logger.info("Loaded %d rows, %d columns", *self.cleaned_df.shape)

    # ── stage 1: fuzzy column matching ────────────────────
    def _map_columns(self):
        df = self.cleaned_df
        # Normalise headers
        df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

        rename_map: Dict[str, str] = {}
        for canonical, candidates in _COLUMN_PATTERNS.items():
            for col in df.columns:
                normalized = col.replace("_", "").replace("-", "").replace(".", "")
                for cand in candidates:
                    cand_norm = cand.replace("_", "").replace("-", "").replace(".", "")
                    if normalized == cand_norm or col == cand:
                        rename_map[col] = canonical
                        break
                if canonical in rename_map.values():
                    break

        df.rename(columns=rename_map, inplace=True)
        self.cleaned_df = df
        logger.info("Column mapping: %s", rename_map)

    # ── stage 2: timestamp parsing ────────────────────────
    def _parse_timestamps(self):
        df = self.cleaned_df
        if "timestamp" not in df.columns:
            # Try to use the index or first column
            if df.index.name and "time" in str(df.index.name).lower():
                df.reset_index(inplace=True)
                df.rename(columns={df.columns[0]: "timestamp"}, inplace=True)
            else:
                # Assume first column is timestamp
                df.rename(columns={df.columns[0]: "timestamp"}, inplace=True)
                self._warnings.append("No timestamp column detected — assumed first column.")

        ts = df["timestamp"]

        # Try numeric first (unix)
        ts_numeric = pd.to_numeric(ts, errors="coerce")
        numeric_mask = ts_numeric.notna()

        if numeric_mask.sum() > len(ts) * 0.5:
            median_val = ts_numeric[numeric_mask].median()
            if median_val > 1e12:
                # milliseconds
                df["timestamp"] = pd.to_datetime(ts_numeric, unit="ms", errors="coerce", utc=True)
                logger.info("Timestamps detected as unix milliseconds.")
            elif median_val > 1e9:
                # seconds
                df["timestamp"] = pd.to_datetime(ts_numeric, unit="s", errors="coerce", utc=True)
                logger.info("Timestamps detected as unix seconds.")
            else:
                df["timestamp"] = pd.to_datetime(ts, errors="coerce", utc=True)
        else:
            df["timestamp"] = pd.to_datetime(ts, errors="coerce", utc=True)
            logger.info("Timestamps parsed as string datetimes.")

        # Ensure UTC
        if df["timestamp"].dt.tz is None:
            df["timestamp"] = df["timestamp"].dt.tz_localize("UTC")

        before = len(df)
        df.dropna(subset=["timestamp"], inplace=True)
        dropped = before - len(df)
        if dropped:
            logger.warning("Dropped %d rows with unparseable timestamps.", dropped)

        self.cleaned_df = df

    # ── stage 3: numeric coercion ─────────────────────────
    @staticmethod
    def _clean_numeric_string(s):
        """Strip $, commas, spaces, and other currency symbols from a value."""
        if isinstance(s, str):
            s = re.sub(r"[$€£¥₹,\s]", "", s)
        return s

    def _coerce_numerics(self):
        df = self.cleaned_df
        numeric_cols = ["open", "high", "low", "close", "volume",
                        "quote_volume", "trade_count",
                        "taker_buy_base_volume", "taker_buy_quote_volume"]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = df[col].apply(self._clean_numeric_string)
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Drop rows where close is NaN (critical column)
        before = len(df)
        df.dropna(subset=["close"], inplace=True)
        dropped = before - len(df)
        if dropped:
            logger.warning("Dropped %d rows with non-numeric close values.", dropped)

        self.cleaned_df = df

    # ── stage 3b: fill missing OHLC from close ───────────
    def _fill_missing_ohlc(self):
        df = self.cleaned_df
        for col in ["open", "high", "low"]:
            if col not in df.columns or df[col].isna().all():
                df[col] = df["close"]
                msg = f"Column '{col}' missing — filled from 'close'."
                logger.warning(msg)
                self._warnings.append(msg)
        if "volume" not in df.columns or df["volume"].isna().all():
            df["volume"] = 0.0
            self._warnings.append("Volume column missing — filled with 0.")

        self.cleaned_df = df

    # ── stage 4: corruption removal ───────────────────────
    def _remove_corrupted_rows(self):
        df = self.cleaned_df
        before = len(df)

        # close must be positive
        df = df[df["close"] > 0]

        # high >= low
        if "high" in df.columns and "low" in df.columns:
            df = df[df["high"] >= df["low"]]

        removed = before - len(df)
        if removed:
            logger.info("Removed %d corrupted rows (close<=0 or high<low).", removed)
        self._corrupted_removed = removed
        self.cleaned_df = df

    # ── stage 5: MAD outlier removal ──────────────────────
    def _remove_outliers(self):
        df = self.cleaned_df.copy()
        if len(df) < 10:
            self._outliers_removed = 0
            return

        returns = np.log(df["close"] / df["close"].shift(1))
        returns = returns.iloc[1:]  # drop first NaN

        median_r = returns.median()
        mad = np.median(np.abs(returns - median_r))
        if mad < 1e-12:
            mad = returns.std()  # fallback
        if mad < 1e-12:
            self._outliers_removed = 0
            return

        z_mad = np.abs(returns - median_r) / mad
        outlier_idx = z_mad[z_mad > self.mad_threshold].index

        before = len(df)
        df.drop(outlier_idx, inplace=True, errors="ignore")
        self._outliers_removed = before - len(df)
        if self._outliers_removed:
            logger.info("Removed %d outlier rows (MAD threshold=%s).",
                        self._outliers_removed, self.mad_threshold)
        self.cleaned_df = df

    # ── stage 6: sort + dedup ─────────────────────────────
    def _sort_and_dedup(self):
        df = self.cleaned_df
        df.sort_values("timestamp", inplace=True)
        before = len(df)
        df.drop_duplicates(subset=["timestamp"], keep="last", inplace=True)
        dupes = before - len(df)
        if dupes:
            logger.info("Removed %d duplicate timestamps.", dupes)
        self._dupes_removed = dupes
        self.cleaned_df = df

    # ── stage 7: timeframe detection + resampling ─────────
    def _detect_and_resample(self):
        df = self.cleaned_df
        if len(df) < 3:
            self._detected_tf = "unknown"
            self._filled_candles = 0
            return

        deltas = df["timestamp"].diff().dropna()
        median_delta = deltas.median()

        # Snap to nearest known timeframe
        best_tf = None
        best_dist = pd.Timedelta(days=999)
        for tf, alias in _TIMEFRAME_MAP.items():
            dist = abs(median_delta - tf)
            if dist < best_dist:
                best_dist = dist
                best_tf = alias

        self._detected_tf = best_tf or "unknown"
        logger.info("Detected timeframe: %s (median delta: %s)", self._detected_tf, median_delta)

        # Check regularity: if >10% gaps, resample
        expected_delta = median_delta
        irregular_count = (deltas > expected_delta * 1.5).sum()
        irregular_pct = irregular_count / len(deltas)

        if irregular_pct > 0.10 and best_tf:
            logger.info("Irregular data (%.1f%% gaps). Resampling to %s.", irregular_pct * 100, best_tf)
            df.set_index("timestamp", inplace=True)
            before_len = len(df)
            df = df.resample(best_tf).agg({
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
            }).dropna(subset=["close"])
            df.reset_index(inplace=True)
            self._filled_candles = max(0, len(df) - before_len)
        else:
            self._filled_candles = 0

        self.cleaned_df = df

    # ── stage 8: final cleanup ────────────────────────────
    def _final_cleanup(self):
        df = self.cleaned_df
        canonical_cols = ["timestamp", "open", "high", "low", "close", "volume"]
        optional_cols = ["quote_volume", "trade_count",
                         "taker_buy_base_volume", "taker_buy_quote_volume"]

        keep = [c for c in canonical_cols + optional_cols if c in df.columns]
        df = df[keep].copy()
        df.reset_index(drop=True, inplace=True)

        # Fill remaining volume NaN with 0
        if "volume" in df.columns:
            df["volume"].fillna(0, inplace=True)

        self.cleaned_df = df

    # ── report ────────────────────────────────────────────
    def _build_report(self):
        df = self.cleaned_df
        self.data_report = {
            "source": "csv",
            "filepath": self.filepath,
            "initial_rows": self._initial_rows,
            "final_rows": len(df),
            "rows_removed_pct": round(100 * (1 - len(df) / max(self._initial_rows, 1)), 2),
            "corrupted_removed": getattr(self, "_corrupted_removed", 0),
            "outliers_removed": getattr(self, "_outliers_removed", 0),
            "duplicates_removed": getattr(self, "_dupes_removed", 0),
            "detected_timeframe": getattr(self, "_detected_tf", "unknown"),
            "filled_candles": getattr(self, "_filled_candles", 0),
            "timestamp_start": str(df["timestamp"].iloc[0]) if len(df) else None,
            "timestamp_end": str(df["timestamp"].iloc[-1]) if len(df) else None,
            "warnings": self._warnings,
        }
        logger.info("Data report: %s", self.data_report)
