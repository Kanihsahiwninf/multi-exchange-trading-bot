"""
asset_ranker.py -- ML-Driven Asset Ranking & Selection
=======================================================
Ranks assets by expected tradability using a composite scoring model.
Learns which assets are worth trading based on historical performance.

Features per asset:
    - Momentum score (multi-horizon consistency)
    - Volatility score (not too low, not too high)
    - Volume score (liquidity)
    - Trend score (ADX-based)
    - IC score (historical signal quality)
    - Mean reversion score (Hurst exponent)
    - Correlation score (low correlation with existing portfolio)

Ranking:
    1. Initially: equal-weighted composite score
    2. After feedback: GBM regressor trained on realized Sharpe
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from scipy import stats

logger = logging.getLogger(__name__)


class AssetRanker:
    """Ranks assets by expected alpha opportunity."""

    def __init__(self, lookback_days: int = 90):
        self.lookback_days = lookback_days
        self.ranker_model = None
        self._is_fitted = False

        # Default scoring weights (before ML training)
        self.weights = {
            "momentum_score": 0.20,
            "volatility_score": 0.15,
            "volume_score": 0.10,
            "trend_score": 0.15,
            "ic_score": 0.25,
            "mean_revert_score": 0.05,
            "correlation_score": 0.10,
        }

    def compute_ranking_features(
        self,
        ohlcv_dict: Dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        """Compute ranking features for a universe of assets.

        Parameters
        ----------
        ohlcv_dict : Dict mapping symbol → DataFrame with OHLCV

        Returns
        -------
        DataFrame with one row per asset and ranking features
        """
        rows = []

        for symbol, df in ohlcv_dict.items():
            if df.empty or len(df) < 50:
                continue

            try:
                feats = self._compute_single_asset_features(symbol, df)
                rows.append(feats)
            except Exception as e:
                logger.debug("Skip %s: %s", symbol, e)

        if not rows:
            return pd.DataFrame()

        features_df = pd.DataFrame(rows)

        # Rank-normalize all scores to [0, 1]
        score_cols = [c for c in features_df.columns if c.endswith("_score")]
        for col in score_cols:
            vals = features_df[col]
            if vals.std() > 1e-10:
                # Percentile rank
                features_df[f"{col}_rank"] = vals.rank(pct=True)
            else:
                features_df[f"{col}_rank"] = 0.5

        return features_df

    def _compute_single_asset_features(
        self, symbol: str, df: pd.DataFrame
    ) -> Dict:
        """Compute all ranking features for a single asset."""
        close = df["close"].values.astype(np.float64)
        volume = df["volume"].values.astype(np.float64) if "volume" in df.columns else np.ones(len(close))
        high = df["high"].values.astype(np.float64) if "high" in df.columns else close
        low = df["low"].values.astype(np.float64) if "low" in df.columns else close
        n = len(close)

        returns = np.diff(np.log(close + 1e-12))

        # ── Momentum Score ─────────────────────────────────
        # Multi-horizon consistency: how many horizons agree on direction?
        mom_scores = []
        for h in [1, 5, 20, 60]:
            if n > h:
                mom = close[-1] / close[-1 - h] - 1
                mom_scores.append(np.sign(mom))
        momentum_score = abs(np.mean(mom_scores)) if mom_scores else 0

        # ── Volatility Score ───────────────────────────────
        # Goldilocks: not too high (dangerous), not too low (no opportunity)
        if len(returns) > 20:
            realized_vol = np.std(returns[-60:]) * np.sqrt(252) if len(returns) >= 60 else np.std(returns) * np.sqrt(252)
            # Optimal vol range: 15-60% annualized
            if 0.15 <= realized_vol <= 0.60:
                volatility_score = 1.0
            elif realized_vol < 0.15:
                volatility_score = realized_vol / 0.15
            else:
                volatility_score = max(0, 1.0 - (realized_vol - 0.60) / 0.40)
        else:
            realized_vol = 0
            volatility_score = 0

        # ── Volume Score ───────────────────────────────────
        avg_volume = np.mean(volume[-20:]) if len(volume) >= 20 else np.mean(volume)
        # Normalize: higher is better, log scale
        volume_score = min(1.0, np.log1p(avg_volume) / 15.0)

        # ── Trend Score ────────────────────────────────────
        # ADX-like: magnitude of price trend
        if n > 28:
            # Simple trend strength: R² of linear regression on close
            x = np.arange(min(60, n))
            y = close[-len(x):]
            slope, _, r_value, _, _ = stats.linregress(x, y)
            trend_score = abs(r_value)  # R² as trend strength
        else:
            trend_score = 0

        # ── IC Score ───────────────────────────────────────
        # Momentum IC: correlation between past momentum and future return
        if n > 50:
            lookback = min(20, n // 4)
            mom_signal = np.zeros(n)
            fwd_ret = np.zeros(n)
            for t in range(lookback, n - lookback):
                mom_signal[t] = close[t] / close[t - lookback] - 1
                fwd_ret[t] = close[t + lookback] / close[t] - 1
            valid = (mom_signal != 0) & (fwd_ret != 0)
            if valid.sum() > 30:
                ic, _ = stats.spearmanr(mom_signal[valid], fwd_ret[valid])
                ic_score = min(1.0, abs(ic) * 10)  # Scale: IC of 0.1 → score 1.0
            else:
                ic_score = 0
        else:
            ic_score = 0

        # ── Mean Reversion Score ───────────────────────────
        # Simplified Hurst exponent proxy
        if len(returns) > 100:
            # Variance ratio test
            r = returns[-100:]
            var_1 = np.var(r)
            # Variance of 5-period returns
            r5 = np.array([np.sum(r[i:i+5]) for i in range(0, len(r)-5, 5)])
            var_5 = np.var(r5) / 5 if len(r5) > 5 else var_1
            vr = var_5 / (var_1 + 1e-10)
            # VR < 1 → mean reverting, VR > 1 → trending
            if vr < 0.8:
                mean_revert_score = 1.0 - vr  # Strong MR
            else:
                mean_revert_score = 0
        else:
            mean_revert_score = 0

        # ── Correlation Score (placeholder — needs portfolio context)
        correlation_score = 0.5  # Default: neutral

        return {
            "symbol": symbol,
            "momentum_score": momentum_score,
            "volatility_score": volatility_score,
            "volume_score": volume_score,
            "trend_score": trend_score,
            "ic_score": ic_score,
            "mean_revert_score": mean_revert_score,
            "correlation_score": correlation_score,
            "realized_vol": realized_vol if 'realized_vol' in dir() else 0,
            "avg_volume": avg_volume,
            "price": close[-1],
            "return_30d": (close[-1] / close[max(0, -30)] - 1) if n > 30 else 0,
        }

    def rank(
        self,
        features_df: pd.DataFrame,
        top_n: int = 10,
        existing_symbols: Optional[List[str]] = None,
    ) -> List[str]:
        """Rank assets and return top-N symbols.

        Parameters
        ----------
        features_df : Output of compute_ranking_features()
        top_n : Number of assets to select
        existing_symbols : Symbols already in portfolio (for correlation filtering)

        Returns
        -------
        List of top-N symbol strings
        """
        if features_df.empty:
            return []

        if self._is_fitted and self.ranker_model is not None:
            return self._rank_with_model(features_df, top_n)
        else:
            return self._rank_with_weights(features_df, top_n)

    def _rank_with_weights(
        self, features_df: pd.DataFrame, top_n: int
    ) -> List[str]:
        """Rank using weighted composite score."""
        score = np.zeros(len(features_df))

        for col, weight in self.weights.items():
            if col in features_df.columns:
                vals = features_df[col].fillna(0).values
                # Min-max normalize
                vmin, vmax = vals.min(), vals.max()
                if vmax - vmin > 1e-10:
                    normalized = (vals - vmin) / (vmax - vmin)
                else:
                    normalized = np.full_like(vals, 0.5)
                score += weight * normalized

        features_df = features_df.copy()
        features_df["composite_score"] = score

        # Sort descending
        ranked = features_df.sort_values("composite_score", ascending=False)
        return ranked["symbol"].head(top_n).tolist()

    def _rank_with_model(
        self, features_df: pd.DataFrame, top_n: int
    ) -> List[str]:
        """Rank using trained ML model."""
        feature_cols = [c for c in self.weights.keys() if c in features_df.columns]
        X = features_df[feature_cols].fillna(0).values
        predictions = self.ranker_model.predict(X)

        features_df = features_df.copy()
        features_df["predicted_sharpe"] = predictions
        ranked = features_df.sort_values("predicted_sharpe", ascending=False)
        return ranked["symbol"].head(top_n).tolist()

    def fit_ranker(
        self,
        historical_features: pd.DataFrame,
        historical_sharpes: np.ndarray,
    ):
        """Train the ranking model on historical data.

        Parameters
        ----------
        historical_features : DataFrame with ranking features
        historical_sharpes : Array of realized Sharpe ratios
        """
        try:
            from sklearn.ensemble import GradientBoostingRegressor
            from sklearn.model_selection import cross_val_score

            feature_cols = [c for c in self.weights.keys() if c in historical_features.columns]
            X = historical_features[feature_cols].fillna(0).values
            y = historical_sharpes

            self.ranker_model = GradientBoostingRegressor(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.1,
                random_state=42,
            )

            # Cross-validate
            scores = cross_val_score(self.ranker_model, X, y, cv=5, scoring="r2")
            logger.info("Ranker CV R²: %.3f ± %.3f", scores.mean(), scores.std())

            # Fit on full data
            self.ranker_model.fit(X, y)
            self._is_fitted = True

            # Update weights from feature importances
            importances = self.ranker_model.feature_importances_
            for i, col in enumerate(feature_cols):
                self.weights[col] = importances[i]

            logger.info("Ranker fitted. Top features: %s",
                         sorted(zip(feature_cols, importances),
                                key=lambda x: -x[1])[:3])

        except ImportError:
            logger.warning("sklearn not available. Using default weights.")

    def print_rankings(
        self, features_df: pd.DataFrame, top_n: int = 15
    ):
        """Print a formatted ranking table."""
        if features_df.empty:
            print("  No assets to rank.")
            return

        ranked = self.rank(features_df, top_n=len(features_df))

        # Reorder features_df by rank
        df = features_df.set_index("symbol").loc[ranked].reset_index()

        print(f"\n{'═'*100}")
        print(f"  ASSET RANKING — Top {min(top_n, len(df))} of {len(df)}")
        print(f"{'═'*100}")
        print(f"  {'Rank':>4} {'Symbol':<12} {'Mom':>6} {'Vol':>6} {'Liq':>6} "
              f"{'Trend':>6} {'IC':>6} {'MR':>6} {'Price':>10} {'Ret30d':>8}")
        print(f"{'─'*100}")

        for i, (_, row) in enumerate(df.iterrows()):
            if i >= top_n:
                break
            print(
                f"  {i+1:>4} {row['symbol']:<12} "
                f"{row.get('momentum_score', 0):>6.2f} "
                f"{row.get('volatility_score', 0):>6.2f} "
                f"{row.get('volume_score', 0):>6.2f} "
                f"{row.get('trend_score', 0):>6.2f} "
                f"{row.get('ic_score', 0):>6.2f} "
                f"{row.get('mean_revert_score', 0):>6.2f} "
                f"${row.get('price', 0):>9,.2f} "
                f"{row.get('return_30d', 0):>+7.1%}"
            )

        print(f"{'═'*100}")
