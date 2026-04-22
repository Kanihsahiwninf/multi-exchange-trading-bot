"""
feature_engineer.py -- Market Feature Engineering (v4)
=======================================================
Balanced directional feature set: momentum + mean-reversion + trend + volatility
+ COMPOSITE SIGNALS (v4).
All features use rolling calculations with strict shift(1) to prevent lookahead.
Z-score normalization with rolling window (168h).

Feature Categories:
    A) Log Returns & Multi-Timeframe Momentum (1h, 4h, 24h, 7d)
    B) Trend: EMA cross, EMA slope, price percentile
    C) Mean Reversion: RSI, price z-score, Bollinger band distance
    D) Trend Strength: ADX, DI spread
    E) Volatility: 24h vol, EWMA vol, vol regime, vol percentile
    F) Market Microstructure: volume z-score, HL range
    G) COMPOSITE SIGNALS: vol-adjusted momentum, trend strength,
       multi-horizon consensus, mean-reversion score, regime interaction
    H) Rolling Z-Score Normalization (window=168)
"""

import pandas as pd
import numpy as np
from typing import List, Optional
import warnings

warnings.filterwarnings('ignore')


class FeatureEngineer:
    """
    Computes market features with ZERO lookahead bias.
    All indicators use shift(1) so the agent only sees past information.
    """

    def __init__(self, df: pd.DataFrame, zscore_window: int = 168):
        self.df = df.copy()
        self.zscore_window = zscore_window
        self._feature_cols: List[str] = []

    def compute_all(self) -> pd.DataFrame:
        """Run all feature computations."""
        self._log_returns()
        self._multi_timeframe_momentum()
        self._trend_structure()
        self._mean_reversion()
        self._adx()
        self._volatility_features()
        self._microstructure()
        self._composite_signals()    # NEW v4
        self._rolling_zscore_normalize()
        return self.df

    # ===========================================================
    #  A) LOG RETURNS + MULTI-TIMEFRAME MOMENTUM
    # ===========================================================

    def _log_returns(self):
        self.df['log_ret'] = np.log(self.df['close'] / self.df['close'].shift(1)).fillna(0)
        self._feature_cols.append('log_ret')

    def _multi_timeframe_momentum(self):
        """1h, 4h, 24h, 7d momentum (shifted)."""
        close = self.df['close']
        for hours in [1, 4, 24, 168]:  # 168h = 7 days
            label = '7d' if hours == 168 else f'{hours}h'
            col = f'mom_{label}'
            self.df[col] = np.log(close / close.shift(hours)).shift(1).fillna(0)
            self._feature_cols.append(col)

    # ===========================================================
    #  B) TREND STRUCTURE
    # ===========================================================

    def _trend_structure(self):
        close = self.df['close']

        # EMA 12 and EMA 26
        ema12 = close.ewm(span=12, adjust=False).mean().shift(1)
        ema26 = close.ewm(span=26, adjust=False).mean().shift(1)

        # EMA crossover signal (normalized)
        self.df['ema_cross'] = ((ema12 - ema26) / (close.shift(1) + 1e-8)).fillna(0)
        self._feature_cols.append('ema_cross')

        # EMA slope (5-bar linear regression slope of EMA12, proxy)
        self.df['ema_slope'] = (ema12 / ema12.shift(5) - 1).fillna(0)
        self._feature_cols.append('ema_slope')

        # Price percentile in rolling 168h window
        rolling_min = close.rolling(168).min().shift(1)
        rolling_max = close.rolling(168).max().shift(1)
        self.df['price_percentile'] = (
            (close.shift(1) - rolling_min) / (rolling_max - rolling_min + 1e-8)
        ).fillna(0.5)
        self._feature_cols.append('price_percentile')

    # ===========================================================
    #  C) MEAN REVERSION
    # ===========================================================

    def _mean_reversion(self):
        close = self.df['close']

        # RSI 14 (shifted, normalized to [0, 1])
        rsi = self._compute_rsi(close, period=14).shift(1)
        self.df['rsi'] = rsi.fillna(50.0) / 100.0
        self._feature_cols.append('rsi')

        # Z-score of price vs rolling 48h mean
        roll_mean_48 = close.rolling(48).mean().shift(1)
        roll_std_48 = close.rolling(48).std().shift(1)
        self.df['zscore_price'] = (
            (close.shift(1) - roll_mean_48) / (roll_std_48 + 1e-8)
        ).fillna(0).clip(-5, 5)
        self._feature_cols.append('zscore_price')

        # Bollinger Band distance: (close - SMA20) / (2 * std20)
        sma20 = close.rolling(20).mean().shift(1)
        std20 = close.rolling(20).std().shift(1)
        self.df['bb_distance'] = (
            (close.shift(1) - sma20) / (2 * std20 + 1e-8)
        ).fillna(0).clip(-3, 3)
        self._feature_cols.append('bb_distance')

        # MACD histogram (normalized)
        ema_fast = close.ewm(span=12, adjust=False).mean()
        ema_slow = close.ewm(span=26, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=9, adjust=False).mean()
        macd_hist = macd_line - signal_line
        self.df['macd_hist'] = (macd_hist / (close + 1e-8)).shift(1).fillna(0)
        self._feature_cols.append('macd_hist')

    def _compute_rsi(self, series: pd.Series, period: int = 14) -> pd.Series:
        delta = series.diff()
        gain = delta.where(delta > 0, 0).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / (loss + 1e-8)
        return 100 - (100 / (1 + rs))

    # ===========================================================
    #  D) TREND STRENGTH — ADX
    # ===========================================================

    def _adx(self, period: int = 14):
        high = self.df['high']
        low = self.df['low']
        close = self.df['close']

        # True Range
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        # Directional Movement
        up_move = high.diff()
        down_move = -low.diff()

        dm_plus = pd.Series(
            np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
            index=self.df.index
        )
        dm_minus = pd.Series(
            np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
            index=self.df.index
        )

        atr = tr.ewm(alpha=1/period, adjust=False).mean()
        di_plus = 100 * dm_plus.ewm(alpha=1/period, adjust=False).mean() / (atr + 1e-8)
        di_minus = 100 * dm_minus.ewm(alpha=1/period, adjust=False).mean() / (atr + 1e-8)

        dx = 100 * (di_plus - di_minus).abs() / (di_plus + di_minus + 1e-8)
        adx = dx.ewm(alpha=1/period, adjust=False).mean()

        self.df['adx'] = (adx / 100.0).shift(1).fillna(0)
        self._feature_cols.append('adx')

        self.df['di_spread'] = ((di_plus - di_minus) / 100.0).shift(1).clip(-1, 1).fillna(0)
        self._feature_cols.append('di_spread')

    # ===========================================================
    #  E) VOLATILITY
    # ===========================================================

    def _volatility_features(self):
        if 'log_ret' not in self.df.columns:
            self._log_returns()

        # 24h rolling vol
        self.df['vol_24h'] = self.df['log_ret'].rolling(24).std().shift(1).fillna(0)
        self._feature_cols.append('vol_24h')

        # EWMA vol (lambda=0.94)
        lam = 0.94
        r2 = self.df['log_ret'].fillna(0).values ** 2
        ewma = np.zeros(len(r2))
        ewma[0] = r2[0]
        for t in range(1, len(r2)):
            ewma[t] = lam * ewma[t - 1] + (1 - lam) * r2[t]
        self.df['vol_ewma'] = pd.Series(np.sqrt(ewma), index=self.df.index).shift(1).fillna(0)
        self._feature_cols.append('vol_ewma')

        # Vol regime binary (24h > 7d * 1.2)
        vol_7d = self.df['log_ret'].rolling(168).std().shift(1).fillna(0)
        self.df['vol_regime'] = (self.df['vol_24h'] > vol_7d * 1.2).astype(float)
        self._feature_cols.append('vol_regime')

        # Vol percentile (rank of 24h vol in 168h window)
        self.df['vol_percentile'] = (
            self.df['vol_24h'].rolling(168).rank(pct=True).shift(1).fillna(0.5)
        )
        self._feature_cols.append('vol_percentile')

    # ===========================================================
    #  F) MICROSTRUCTURE
    # ===========================================================

    def _microstructure(self):
        volume = self.df['volume']
        close = self.df['close']

        # Volume z-score
        vol_mean = volume.rolling(24).mean().shift(1)
        vol_std = volume.rolling(24).std().shift(1)
        self.df['vol_zscore'] = ((volume.shift(1) - vol_mean) / (vol_std + 1e-8)).fillna(0)
        self._feature_cols.append('vol_zscore')

        # High-low range (normalized)
        self.df['hl_range'] = (
            (self.df['high'] - self.df['low']) / (close + 1e-8)
        ).shift(1).fillna(0)
        self._feature_cols.append('hl_range')

    # ===========================================================
    #  G) COMPOSITE SIGNALS (v4 — designed to boost IC)
    # ===========================================================

    def _composite_signals(self):
        """Multi-horizon composite features with stronger alphas.

        These combine multiple raw features to produce
        signals with higher IC and better persistence.
        """
        close = self.df['close']

        # 1. Vol-adjusted momentum 4h: mom / vol → signal-to-noise
        vol_24h = self.df.get('vol_24h', pd.Series(0.01, index=self.df.index))
        mom_4h = self.df.get('mom_4h', pd.Series(0.0, index=self.df.index))
        mom_24h = self.df.get('mom_24h', pd.Series(0.0, index=self.df.index))
        safe_vol = vol_24h.clip(lower=0.001)

        self.df['vol_adj_mom_4h'] = (mom_4h / safe_vol).clip(-10, 10).fillna(0)
        self._feature_cols.append('vol_adj_mom_4h')

        # 2. Vol-adjusted momentum 24h
        self.df['vol_adj_mom_24h'] = (mom_24h / safe_vol).clip(-10, 10).fillna(0)
        self._feature_cols.append('vol_adj_mom_24h')

        # 3. Trend strength: ADX * sign(DI spread)
        adx = self.df.get('adx', pd.Series(0.0, index=self.df.index))
        di_spread = self.df.get('di_spread', pd.Series(0.0, index=self.df.index))
        self.df['trend_strength'] = (adx * np.sign(di_spread)).fillna(0)
        self._feature_cols.append('trend_strength')

        # 4. Multi-horizon consensus: sign agreement across timeframes
        mom_1h = self.df.get('mom_1h', pd.Series(0.0, index=self.df.index))
        mom_7d = self.df.get('mom_7d', pd.Series(0.0, index=self.df.index))
        consensus = (
            np.sign(mom_1h) + np.sign(mom_4h) +
            np.sign(mom_24h) + np.sign(mom_7d)
        ) / 4.0
        self.df['multi_horizon_consensus'] = consensus.fillna(0)
        self._feature_cols.append('multi_horizon_consensus')

        # 5. Mean reversion score: RSI deviation * BB distance
        rsi = self.df.get('rsi', pd.Series(0.5, index=self.df.index))
        bb_dist = self.df.get('bb_distance', pd.Series(0.0, index=self.df.index))
        rsi_dev = (rsi - 0.5) * 2  # center at 0, range [-1, 1]
        self.df['mean_revert_score'] = (rsi_dev * bb_dist).clip(-3, 3).fillna(0)
        self._feature_cols.append('mean_revert_score')

        # 6. Vol regime interaction: momentum * regime
        vol_regime = self.df.get('vol_regime', pd.Series(0.0, index=self.df.index))
        # During high-vol regime, momentum is amplified
        self.df['regime_momentum'] = (mom_24h * (1 + vol_regime)).clip(-0.5, 0.5).fillna(0)
        self._feature_cols.append('regime_momentum')

    # ===========================================================
    #  H) ROLLING Z-SCORE NORMALIZATION
    # ===========================================================

    def _rolling_zscore_normalize(self):
        """Z-score all features with rolling window. No lookahead."""
        w = self.zscore_window
        for col in self._feature_cols:
            if col not in self.df.columns:
                continue
            series = self.df[col]
            roll_mean = series.rolling(w, min_periods=max(w // 4, 5)).mean().shift(1)
            roll_std = series.rolling(w, min_periods=max(w // 4, 5)).std().shift(1)
            self.df[f'{col}_z'] = ((series - roll_mean) / (roll_std + 1e-8)).fillna(0).clip(-5, 5)

    # ===========================================================
    #  Accessors
    # ===========================================================

    def get_feature_columns(self) -> List[str]:
        return self._feature_cols.copy()

    def get_z_columns(self) -> List[str]:
        return [c for c in self.df.columns if c.endswith('_z')]
