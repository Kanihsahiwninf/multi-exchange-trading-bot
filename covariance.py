"""
covariance.py -- Production Covariance Estimation
===================================================
Real quant covariance estimation with shrinkage.
Not just df.cov() — uses Ledoit-Wolf, EWMA, and Gerber methods.

Usage:
    estimator = CovarianceEstimator()
    cov = estimator.estimate(returns_df, method="ledoit_wolf")
    corr = estimator.estimate_correlation(returns_df)
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class CovarianceEstimator:
    """Production covariance estimation with shrinkage and robustness."""

    def estimate(
        self,
        returns: pd.DataFrame,
        method: str = "ledoit_wolf",
    ) -> np.ndarray:
        """Estimate covariance matrix.

        Parameters
        ----------
        returns : DataFrame of asset returns (columns = assets)
        method : 'sample', 'ledoit_wolf', 'ewma', 'gerber'

        Returns
        -------
        N×N covariance matrix as numpy array
        """
        if returns.empty or returns.shape[1] < 2:
            n = max(returns.shape[1], 1)
            return np.eye(n) * 0.01

        # Drop NaN rows
        clean = returns.dropna()
        if len(clean) < 10:
            return np.eye(returns.shape[1]) * 0.01

        if method == "sample":
            return self._sample_covariance(clean)
        elif method == "ledoit_wolf":
            return self._ledoit_wolf(clean)
        elif method == "ewma":
            return self._ewma_covariance(clean)
        elif method == "gerber":
            return self._gerber_covariance(clean)
        else:
            raise ValueError(f"Unknown method: {method}")

    def estimate_correlation(self, returns: pd.DataFrame) -> np.ndarray:
        """Estimate correlation matrix using Ledoit-Wolf shrinkage."""
        cov = self.estimate(returns, method="ledoit_wolf")
        std = np.sqrt(np.diag(cov))
        std[std < 1e-10] = 1.0
        corr = cov / np.outer(std, std)
        # Clip to [-1, 1]
        corr = np.clip(corr, -1, 1)
        np.fill_diagonal(corr, 1.0)
        return corr

    def get_eigenvalue_spectrum(self, cov: np.ndarray) -> Dict:
        """Diagnose how many independent risk factors exist.

        Returns
        -------
        dict with: eigenvalues, explained_variance_ratio, n_effective_factors
        """
        eigenvalues = np.linalg.eigvalsh(cov)
        eigenvalues = np.sort(eigenvalues)[::-1]  # descending

        total = np.sum(eigenvalues)
        explained = eigenvalues / (total + 1e-10)
        cumulative = np.cumsum(explained)

        # Number of factors explaining 90% of variance
        n_90 = int(np.searchsorted(cumulative, 0.90)) + 1

        # Effective number of factors (using entropy)
        p = explained[explained > 0]
        entropy = -np.sum(p * np.log(p + 1e-10))
        n_effective = np.exp(entropy)

        return {
            "eigenvalues": eigenvalues,
            "explained_variance_ratio": explained,
            "cumulative_explained": cumulative,
            "n_factors_90pct": n_90,
            "n_effective_factors": n_effective,
            "concentration_ratio": explained[0] if len(explained) > 0 else 1.0,
        }

    # ─────────────────────────────────────────────────────
    #  METHODS
    # ─────────────────────────────────────────────────────

    def _sample_covariance(self, returns: pd.DataFrame) -> np.ndarray:
        """Raw sample covariance (noisy, for reference)."""
        return returns.cov().values

    def _ledoit_wolf(self, returns: pd.DataFrame) -> np.ndarray:
        """Ledoit-Wolf shrinkage estimator.

        Shrinks the sample covariance toward a structured target
        (scaled identity) to reduce estimation error.
        Optimal for N < T regime.
        """
        try:
            from sklearn.covariance import LedoitWolf
            lw = LedoitWolf()
            lw.fit(returns.values)
            return lw.covariance_
        except ImportError:
            # Manual implementation
            return self._ledoit_wolf_manual(returns.values)

    def _ledoit_wolf_manual(self, X: np.ndarray) -> np.ndarray:
        """Manual Ledoit-Wolf shrinkage (no sklearn dependency)."""
        n, p = X.shape
        sample_cov = np.cov(X, rowvar=False)

        # Target: scaled identity
        mu = np.trace(sample_cov) / p
        target = mu * np.eye(p)

        # Compute optimal shrinkage intensity
        delta = sample_cov - target
        sum_sq = np.sum(delta ** 2)

        # Estimate of (asymptotic) mean squared error of sample cov
        X_centered = X - X.mean(axis=0)
        b_bar_sq = 0
        for i in range(n):
            xi = X_centered[i:i + 1, :]
            b_bar_sq += np.sum((xi.T @ xi - sample_cov) ** 2)
        b_bar_sq /= (n ** 2)

        # Shrinkage intensity
        alpha = min(b_bar_sq / (sum_sq + 1e-10), 1.0)
        alpha = max(alpha, 0.0)

        shrunk = alpha * target + (1 - alpha) * sample_cov
        return shrunk

    def _ewma_covariance(
        self, returns: pd.DataFrame, half_life: int = 60
    ) -> np.ndarray:
        """Exponentially weighted covariance (captures regime changes).

        Parameters
        ----------
        half_life : Half-life in bars for exponential decay
        """
        lam = 1 - np.log(2) / half_life
        X = returns.values
        n, p = X.shape

        # Initialize with sample cov
        cov = np.cov(X[:min(20, n)], rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[cov]])

        for t in range(1, n):
            x = X[t:t + 1, :]  # 1×p
            cov = lam * cov + (1 - lam) * (x.T @ x)

        return cov

    def _gerber_covariance(
        self, returns: pd.DataFrame, threshold: float = 0.5
    ) -> np.ndarray:
        """Gerber statistic-based covariance (robust to outliers).

        Only counts concordant/discordant moves that exceed a threshold
        relative to each asset's standard deviation.
        """
        X = returns.values
        n, p = X.shape
        stds = np.std(X, axis=0)

        # Threshold in terms of standard deviations
        thresholds = threshold * stds

        # Concordance matrix
        H = np.zeros((p, p))
        for t in range(n):
            for i in range(p):
                for j in range(i, p):
                    xi = X[t, i]
                    xj = X[t, j]
                    if abs(xi) > thresholds[i] and abs(xj) > thresholds[j]:
                        if np.sign(xi) == np.sign(xj):
                            H[i, j] += 1
                            H[j, i] += 1
                        else:
                            H[i, j] -= 1
                            H[j, i] -= 1

        # Normalize
        H /= (n + 1e-8)

        # Convert to covariance: Σ = diag(σ) · H · diag(σ)
        D = np.diag(stds)
        cov = D @ H @ D

        # Ensure positive semi-definite
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        eigenvalues = np.maximum(eigenvalues, 1e-8)
        cov = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T

        return cov
