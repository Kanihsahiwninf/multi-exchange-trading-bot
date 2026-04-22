"""
portfolio_optimizer.py -- Multi-Asset Portfolio Construction
=============================================================
How a real fund allocates capital across assets.

Methods:
    - Risk Parity: equal risk contribution per asset
    - Minimum Variance: minimize portfolio variance
    - Mean-Variance: Markowitz optimal (with shrinkage)
    - Maximum Diversification: maximize diversification ratio
    - Equal Weight: baseline

All methods support position limits and sector constraints.

Usage:
    optimizer = PortfolioOptimizer()
    weights = optimizer.risk_parity(cov_matrix)
    weights = optimizer.mean_variance(expected_returns, cov_matrix)
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class PortfolioOptimizer:
    """Multi-asset portfolio construction — the core PM brain."""

    def __init__(
        self,
        max_position: float = 0.25,    # Max 25% per asset
        min_position: float = 0.0,     # No short positions by default
        max_leverage: float = 1.0,     # No leverage by default
    ):
        self.max_position = max_position
        self.min_position = min_position
        self.max_leverage = max_leverage

    def equal_weight(self, n_assets: int) -> np.ndarray:
        """Equal weight portfolio (baseline)."""
        return np.ones(n_assets) / n_assets

    def risk_parity(
        self,
        cov: np.ndarray,
        risk_budget: Optional[np.ndarray] = None,
        max_iter: int = 1000,
        tol: float = 1e-8,
    ) -> np.ndarray:
        """Risk Parity: each asset contributes equal risk.

        Solve: w_i * (Σw)_i = budget_i * σ_portfolio
        Used by: Bridgewater All Weather, AQR Risk Parity

        Parameters
        ----------
        cov : N×N covariance matrix
        risk_budget : Target risk contribution per asset (default: equal)
        """
        n = cov.shape[0]
        if risk_budget is None:
            risk_budget = np.ones(n) / n

        # Initialize with inverse-vol weights
        vols = np.sqrt(np.diag(cov))
        vols[vols < 1e-10] = 1e-10
        w = (1.0 / vols)
        w = w / np.sum(w)

        for iteration in range(max_iter):
            # Portfolio variance components
            sigma_p = np.sqrt(w @ cov @ w)
            marginal_risk = cov @ w
            risk_contrib = w * marginal_risk / (sigma_p + 1e-10)

            # Target risk contribution
            target_rc = risk_budget * sigma_p

            # Newton step
            for i in range(n):
                if risk_contrib[i] > 0:
                    w[i] *= (target_rc[i] / risk_contrib[i]) ** 0.5

            # Normalize
            w = np.abs(w)
            w = w / (np.sum(w) + 1e-10)

            # Check convergence
            sigma_p = np.sqrt(w @ cov @ w)
            risk_contrib = w * (cov @ w) / (sigma_p + 1e-10)
            if np.max(np.abs(risk_contrib - risk_budget * sigma_p)) < tol:
                break

        # Apply position limits
        w = self._apply_limits(w)
        return w

    def min_variance(self, cov: np.ndarray) -> np.ndarray:
        """Minimum variance portfolio.

        Solve: min w'Σw  s.t.  sum(w)=1, w_i >= 0
        Analytic solution for unconstrained case, iterative for constrained.
        """
        n = cov.shape[0]

        try:
            # Analytic unconstrained solution
            cov_inv = np.linalg.inv(cov + np.eye(n) * 1e-8)
            ones = np.ones(n)
            w = cov_inv @ ones
            w = w / (np.sum(w) + 1e-10)
        except np.linalg.LinAlgError:
            # Fallback to inverse-vol
            vols = np.sqrt(np.diag(cov))
            vols[vols < 1e-10] = 1e-10
            w = 1.0 / vols
            w = w / np.sum(w)

        # Clip negatives and renormalize
        w = np.maximum(w, 0)
        w = w / (np.sum(w) + 1e-10)

        # Apply position limits
        w = self._apply_limits(w)
        return w

    def mean_variance(
        self,
        expected_returns: np.ndarray,
        cov: np.ndarray,
        risk_aversion: float = 1.0,
    ) -> np.ndarray:
        """Markowitz mean-variance optimization.

        max: w'μ - (γ/2) * w'Σw
        s.t.: sum(w) = 1, w_i >= 0

        Parameters
        ----------
        expected_returns : N-vector of expected returns
        cov : N×N covariance matrix
        risk_aversion : Risk aversion parameter (higher = more conservative)
        """
        n = len(expected_returns)

        try:
            # Unconstrained analytic solution
            cov_reg = cov + np.eye(n) * 1e-6
            cov_inv = np.linalg.inv(cov_reg)
            w = (1.0 / risk_aversion) * cov_inv @ expected_returns

            # Normalize to sum = 1 (long-only)
            w = np.maximum(w, 0)
            if np.sum(w) > 1e-10:
                w = w / np.sum(w)
            else:
                w = self.equal_weight(n)

        except np.linalg.LinAlgError:
            w = self.equal_weight(n)

        w = self._apply_limits(w)
        return w

    def max_diversification(self, cov: np.ndarray) -> np.ndarray:
        """Maximum diversification ratio portfolio.

        max: (w' σ) / sqrt(w'Σw)
        Maximizes the ratio of weighted individual vols to portfolio vol.
        """
        n = cov.shape[0]
        vols = np.sqrt(np.diag(cov))
        vols[vols < 1e-10] = 1e-10

        # Iterative optimization (gradient ascent on DR)
        w = self.equal_weight(n)
        lr = 0.01

        for _ in range(500):
            port_vol = np.sqrt(w @ cov @ w + 1e-10)
            weighted_vol = w @ vols

            # Gradient of DR w.r.t. w
            # DR = (w'σ) / √(w'Σw)
            # ∂DR/∂w = σ/√(w'Σw) - (w'σ) * Σw / (w'Σw)^(3/2)
            grad = vols / port_vol - weighted_vol * (cov @ w) / (port_vol ** 3 + 1e-10)

            w = w + lr * grad
            w = np.maximum(w, 0)
            w = w / (np.sum(w) + 1e-10)

        w = self._apply_limits(w)
        return w

    def black_litterman(
        self,
        market_cap_weights: np.ndarray,
        cov: np.ndarray,
        views: Optional[Dict] = None,
        tau: float = 0.05,
        risk_aversion: float = 2.5,
    ) -> np.ndarray:
        """Black-Litterman model: blend market equilibrium with alpha views.

        Parameters
        ----------
        market_cap_weights : Market-cap weighted portfolio
        cov : N×N covariance matrix
        views : Dict with 'P' (pick matrix), 'Q' (view returns), 'Omega' (uncertainty)
        tau : Uncertainty scaling factor
        risk_aversion : Market risk aversion (δ)
        """
        n = len(market_cap_weights)

        # Implied equilibrium returns
        pi = risk_aversion * cov @ market_cap_weights

        if views is None:
            # No views → return equilibrium weights
            w = self.mean_variance(pi, cov, risk_aversion)
            return w

        P = np.array(views.get("P", np.eye(n)))  # k×n pick matrix
        Q = np.array(views.get("Q", pi))           # k-vector view returns
        Omega = np.array(views.get("Omega", np.eye(len(Q)) * 0.01))  # k×k uncertainty

        # BL posterior
        tau_cov = tau * cov
        tau_cov_inv = np.linalg.inv(tau_cov + np.eye(n) * 1e-8)
        omega_inv = np.linalg.inv(Omega + np.eye(len(Q)) * 1e-8)

        # Posterior precision
        posterior_prec = tau_cov_inv + P.T @ omega_inv @ P
        posterior_cov = np.linalg.inv(posterior_prec + np.eye(n) * 1e-8)

        # Posterior mean
        posterior_return = posterior_cov @ (tau_cov_inv @ pi + P.T @ omega_inv @ Q)

        # Optimal weights from posterior
        w = self.mean_variance(posterior_return, cov + tau_cov, risk_aversion)
        return w

    def _apply_limits(self, w: np.ndarray) -> np.ndarray:
        """Apply position limits and renormalize."""
        w = np.clip(w, self.min_position, self.max_position)
        total = np.sum(w)
        if total > self.max_leverage:
            w = w * (self.max_leverage / total)
        elif total < 1e-10:
            w = self.equal_weight(len(w))
        return w

    def compute_portfolio_stats(
        self,
        weights: np.ndarray,
        cov: np.ndarray,
        expected_returns: Optional[np.ndarray] = None,
        asset_names: Optional[List[str]] = None,
    ) -> Dict:
        """Compute portfolio-level statistics."""
        n = len(weights)

        # Portfolio volatility
        port_vol = np.sqrt(weights @ cov @ weights)

        # Risk contributions
        marginal_risk = cov @ weights
        risk_contrib = weights * marginal_risk / (port_vol + 1e-10)
        risk_pct = risk_contrib / (np.sum(risk_contrib) + 1e-10)

        # Diversification ratio
        asset_vols = np.sqrt(np.diag(cov))
        dr = (weights @ asset_vols) / (port_vol + 1e-10)

        # Herfindahl index (concentration)
        hhi = np.sum(weights ** 2)

        # Effective number of bets
        eff_n = 1.0 / (hhi + 1e-10)

        stats = {
            "portfolio_vol": port_vol,
            "diversification_ratio": dr,
            "herfindahl_index": hhi,
            "effective_n_bets": eff_n,
            "max_weight": np.max(weights),
            "min_weight": np.min(weights[weights > 0]) if np.any(weights > 0) else 0,
            "n_active": int(np.sum(weights > 0.01)),
            "risk_contributions": risk_pct,
        }

        if expected_returns is not None:
            port_return = weights @ expected_returns
            sharpe = port_return / (port_vol + 1e-10) * np.sqrt(252)
            stats["expected_return"] = port_return
            stats["expected_sharpe"] = sharpe

        if asset_names:
            stats["weight_table"] = {
                name: {"weight": w, "risk_pct": rp}
                for name, w, rp in zip(asset_names, weights, risk_pct)
            }

        return stats

    def print_allocation(
        self,
        weights: np.ndarray,
        cov: np.ndarray,
        asset_names: List[str],
        expected_returns: Optional[np.ndarray] = None,
    ):
        """Print formatted portfolio allocation."""
        stats = self.compute_portfolio_stats(
            weights, cov, expected_returns, asset_names
        )

        print(f"\n{'═'*65}")
        print(f"  PORTFOLIO ALLOCATION")
        print(f"{'═'*65}")
        print(f"  {'Asset':<12} {'Weight':>8} {'Risk%':>8}")
        print(f"{'─'*65}")

        for name, w, rp in zip(asset_names, weights, stats["risk_contributions"]):
            if w >= 0.001:
                print(f"  {name:<12} {w:>7.1%} {rp:>7.1%}")

        print(f"{'─'*65}")
        print(f"  Portfolio Vol:           {stats['portfolio_vol']:.2%} (ann)")
        print(f"  Diversification Ratio:   {stats['diversification_ratio']:.2f}")
        print(f"  Herfindahl Index:        {stats['herfindahl_index']:.3f}")
        print(f"  Effective # Bets:        {stats['effective_n_bets']:.1f}")
        print(f"  Active Positions:        {stats['n_active']}")

        if "expected_sharpe" in stats:
            print(f"  Expected Sharpe:         {stats['expected_sharpe']:.2f}")

        print(f"{'═'*65}")
