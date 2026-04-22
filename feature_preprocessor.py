"""
Feature Preprocessor — Advanced Quant Features
===============================================
Computes quant-level preprocessing features on a canonical OHLCV DataFrame.

Features computed:
  A) Log returns
  B) Volatility estimators (Parkinson, Garman-Klass, Rogers-Satchell)
  C) Rolling realized volatility
  D) EWMA volatility
  E) Fractional differentiation (configurable d)
  F) Hurst exponent (rolling R/S)
  G) Shannon entropy + approximate entropy
  H) Market impact proxy
  Z) Z-score normalization of all numeric feature columns
"""

import logging
import numpy as np
import pandas as pd
from typing import Optional

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


class FeaturePreprocessor:
    """Computes advanced quant features on a canonical OHLCV DataFrame."""

    def __init__(
        self,
        df: pd.DataFrame,
        window: int = 20,
        ewma_lambda: float = 0.94,
        frac_diff_d: float = 0.4,
        hurst_window: int = 100,
        entropy_window: int = 50,
    ):
        self.df = df.copy()
        self.window = window
        self.ewma_lambda = ewma_lambda
        self.frac_diff_d = frac_diff_d
        self.hurst_window = hurst_window
        self.entropy_window = entropy_window
        self._feature_cols: list = []

    def compute_all(self) -> pd.DataFrame:
        """Run all feature computations and return the enhanced DataFrame."""
        self._log_returns()
        self._parkinson_volatility()
        self._garman_klass_volatility()
        self._rogers_satchell_volatility()
        self._rolling_realized_volatility()
        self._ewma_volatility()
        self._fractional_differentiation()
        self._hurst_exponent()
        self._shannon_entropy()
        self._approximate_entropy()
        self._market_impact()
        self._zscore_normalize()
        return self.df

    # ── A) Log Returns ────────────────────────────────────
    def _log_returns(self):
        self.df["log_ret"] = np.log(self.df["close"] / self.df["close"].shift(1))
        self._feature_cols.append("log_ret")

    # ── B1) Parkinson Volatility ──────────────────────────
    def _parkinson_volatility(self):
        """σ² = (1 / (4·ln2)) · (ln(H/L))²"""
        hl = np.log(self.df["high"] / self.df["low"])
        self.df["vol_parkinson"] = (
            hl.rolling(self.window).apply(
                lambda x: np.sqrt((1 / (4 * np.log(2))) * np.mean(x**2)),
                raw=True,
            )
        )
        self._feature_cols.append("vol_parkinson")

    # ── B2) Garman-Klass Volatility ─────────────────────
    def _garman_klass_volatility(self):
        """GK = 0.5·ln(H/L)² - (2ln2-1)·ln(C/O)²"""
        hl2 = np.log(self.df["high"] / self.df["low"]) ** 2
        co2 = np.log(self.df["close"] / self.df["open"]) ** 2
        gk = 0.5 * hl2 - (2 * np.log(2) - 1) * co2
        self.df["vol_garman_klass"] = gk.rolling(self.window).apply(
            lambda x: np.sqrt(np.mean(x)), raw=True
        )
        self._feature_cols.append("vol_garman_klass")

    # ── B3) Rogers-Satchell Volatility ───────────────────
    def _rogers_satchell_volatility(self):
        """RS = ln(H/C)·ln(H/O) + ln(L/C)·ln(L/O)"""
        hc = np.log(self.df["high"] / self.df["close"])
        ho = np.log(self.df["high"] / self.df["open"])
        lc = np.log(self.df["low"] / self.df["close"])
        lo = np.log(self.df["low"] / self.df["open"])
        rs = hc * ho + lc * lo
        self.df["vol_rogers_satchell"] = rs.rolling(self.window).apply(
            lambda x: np.sqrt(np.mean(x)), raw=True
        )
        self._feature_cols.append("vol_rogers_satchell")

    # ── C) Rolling Realized Volatility ───────────────────
    def _rolling_realized_volatility(self):
        """RV_t = sqrt(sum r²)"""
        if "log_ret" not in self.df.columns:
            self._log_returns()
        r2 = self.df["log_ret"] ** 2
        self.df["realized_vol"] = r2.rolling(self.window).sum().apply(np.sqrt)
        self._feature_cols.append("realized_vol")

    # ── D) EWMA Volatility ──────────────────────────────
    def _ewma_volatility(self):
        """σ²_t = λ·σ²_{t-1} + (1-λ)·r²_t"""
        if "log_ret" not in self.df.columns:
            self._log_returns()

        lam = self.ewma_lambda
        r2 = self.df["log_ret"].values ** 2
        ewma = np.zeros(len(r2))
        ewma[0] = r2[0] if not np.isnan(r2[0]) else 0

        for t in range(1, len(r2)):
            r2_val = r2[t] if not np.isnan(r2[t]) else 0
            ewma[t] = lam * ewma[t - 1] + (1 - lam) * r2_val

        self.df["vol_ewma"] = np.sqrt(ewma)
        self._feature_cols.append("vol_ewma")

    # ── E) Fractional Differentiation ────────────────────
    def _fractional_differentiation(self):
        """
        Applies fractional differencing to close price to make it stationary
        while retaining memory. Uses weights w_k = -w_{k-1}·(d-k+1)/k.
        """
        d = self.frac_diff_d
        series = self.df["close"].values
        n = len(series)

        # Compute weights
        weights = [1.0]
        k = 1
        while True:
            w = -weights[-1] * (d - k + 1) / k
            if abs(w) < 1e-5:
                break
            weights.append(w)
            k += 1
            if k > n:
                break

        weights = np.array(weights)
        width = len(weights)

        frac_diff = np.full(n, np.nan)
        for t in range(width - 1, n):
            frac_diff[t] = np.dot(weights, series[t - width + 1 : t + 1][::-1])

        self.df["frac_diff_close"] = frac_diff
        self._feature_cols.append("frac_diff_close")
        logger.info("Fractional diff (d=%.2f): %d weights computed.", d, width)

    # ── F) Hurst Exponent (rolling R/S) ──────────────────
    def _hurst_exponent(self):
        """
        Estimates Hurst exponent using rescaled range (R/S) analysis.
        H > 0.5 → trending, H < 0.5 → mean-reverting, H ≈ 0.5 → random walk.
        """
        if "log_ret" not in self.df.columns:
            self._log_returns()

        def _rs_hurst(ts):
            if len(ts) < 20 or np.std(ts) < 1e-10:
                return np.nan
            # Split into sub-series and compute R/S for different lag sizes
            n = len(ts)
            lags = range(2, min(n // 2, 50))
            rs_list = []
            ns_list = []
            for lag in lags:
                chunks = [ts[i : i + lag] for i in range(0, n - lag + 1, lag)]
                r_s_vals = []
                for chunk in chunks:
                    if len(chunk) < 2:
                        continue
                    m = np.mean(chunk)
                    y = np.cumsum(chunk - m)
                    r = np.max(y) - np.min(y)
                    s = np.std(chunk, ddof=1)
                    if s > 1e-10:
                        r_s_vals.append(r / s)
                if r_s_vals:
                    rs_list.append(np.log(np.mean(r_s_vals)))
                    ns_list.append(np.log(lag))

            if len(rs_list) < 3:
                return np.nan

            # linear regression slope = Hurst exponent
            coeffs = np.polyfit(ns_list, rs_list, 1)
            return coeffs[0]

        self.df["hurst"] = (
            self.df["log_ret"]
            .rolling(self.hurst_window)
            .apply(_rs_hurst, raw=True)
        )
        self._feature_cols.append("hurst")

    # ── G1) Shannon Entropy ──────────────────────────────
    def _shannon_entropy(self):
        """Shannon entropy of rolling return distribution (binned into 10 buckets)."""
        if "log_ret" not in self.df.columns:
            self._log_returns()

        def _entropy(x):
            x = x[~np.isnan(x)]
            if len(x) < 5:
                return np.nan
            counts, _ = np.histogram(x, bins=10)
            probs = counts / counts.sum()
            probs = probs[probs > 0]
            return -np.sum(probs * np.log2(probs))

        self.df["shannon_entropy"] = (
            self.df["log_ret"].rolling(self.entropy_window).apply(_entropy, raw=True)
        )
        self._feature_cols.append("shannon_entropy")

    # ── G2) Approximate Entropy ──────────────────────────
    def _approximate_entropy(self):
        """
        Approximate entropy (ApEn) — measures unpredictability.
        Lower values → more regular/predictable.
        """
        if "log_ret" not in self.df.columns:
            self._log_returns()

        def _apen(u, m=2, r_mult=0.2):
            u = u[~np.isnan(u)]
            n = len(u)
            if n < m + 1:
                return np.nan
            r = r_mult * np.std(u)
            if r < 1e-10:
                return np.nan

            def _phi(m_):
                patterns = np.array([u[i : i + m_] for i in range(n - m_ + 1)])
                count = 0
                total = len(patterns)
                for i in range(total):
                    diffs = np.max(np.abs(patterns - patterns[i]), axis=1)
                    count += np.sum(diffs <= r)
                return np.log(count / total)

            return abs(_phi(m) - _phi(m + 1))

        self.df["approx_entropy"] = (
            self.df["log_ret"]
            .rolling(self.entropy_window)
            .apply(lambda x: _apen(x), raw=True)
        )
        self._feature_cols.append("approx_entropy")

    # ── H) Market Impact Proxy ───────────────────────────
    def _market_impact(self):
        """impact_t = |r_t| / volume_t"""
        if "log_ret" not in self.df.columns:
            self._log_returns()
        self.df["market_impact"] = np.abs(self.df["log_ret"]) / (self.df["volume"] + 1e-10)
        self._feature_cols.append("market_impact")

    # ── Z) Z-Score Normalization ─────────────────────────
    def _zscore_normalize(self):
        """Z-score normalize all computed feature columns for model readiness."""
        for col in self._feature_cols:
            if col in self.df.columns:
                mean = self.df[col].mean()
                std = self.df[col].std()
                if std > 1e-10:
                    self.df[f"{col}_z"] = (self.df[col] - mean) / std
                else:
                    self.df[f"{col}_z"] = 0.0

    def get_feature_columns(self):
        """Return the list of raw feature column names (before z-score)."""
        return self._feature_cols.copy()
