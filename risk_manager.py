"""
risk_manager.py -- Portfolio-Level Risk Management
====================================================
Professional risk controls — what keeps you alive.

Enforces:
    - Position limits (max per asset, max per sector)
    - Correlation constraints (reject highly correlated additions)
    - Volatility targeting (scale to target vol)
    - Value-at-Risk (VaR) limits
    - Drawdown-based deleveraging
    - Concentration limits (Herfindahl)
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class RiskManager:
    """Portfolio-level risk management — what keeps you alive."""

    def __init__(
        self,
        max_position_pct: float = 0.20,       # 20% max per asset
        max_sector_pct: float = 0.40,          # 40% max per sector
        max_correlation: float = 0.70,         # Reject if avg corr > 70%
        max_portfolio_vol: float = 0.25,       # 25% annual vol target
        max_drawdown: float = 0.15,            # 15% max drawdown
        var_confidence: float = 0.95,          # 95% VaR
        max_herfindahl: float = 0.25,          # Concentration limit
    ):
        self.max_position_pct = max_position_pct
        self.max_sector_pct = max_sector_pct
        self.max_correlation = max_correlation
        self.max_portfolio_vol = max_portfolio_vol
        self.max_drawdown = max_drawdown
        self.var_confidence = var_confidence
        self.max_herfindahl = max_herfindahl

        # State
        self.peak_value = None
        self.current_drawdown = 0.0
        self.deleverage_active = False

    def validate_portfolio(
        self,
        weights: np.ndarray,
        asset_names: List[str],
        sectors: List[str],
        cov: np.ndarray,
        returns: Optional[pd.DataFrame] = None,
    ) -> Dict:
        """Run all risk checks on a proposed portfolio.

        Returns
        -------
        dict with: passed (bool), violations (list), adjusted_weights (array)
        """
        violations = []
        adjusted = weights.copy()

        # 1. Position limits
        pos_violations = self.check_position_limits(adjusted, asset_names)
        if pos_violations:
            violations.extend(pos_violations)
            adjusted = np.clip(adjusted, 0, self.max_position_pct)
            adjusted = adjusted / (np.sum(adjusted) + 1e-10)

        # 2. Sector limits
        sector_violations = self.check_sector_limits(adjusted, sectors)
        if sector_violations:
            violations.extend(sector_violations)
            adjusted = self._enforce_sector_limits(adjusted, sectors)

        # 3. Concentration limit
        hhi = np.sum(adjusted ** 2)
        if hhi > self.max_herfindahl:
            violations.append(
                f"HHI={hhi:.3f} > {self.max_herfindahl:.3f} — too concentrated"
            )
            # Push toward equal weight to reduce concentration
            eq = np.ones(len(adjusted)) / len(adjusted)
            alpha = 0.5
            adjusted = alpha * eq + (1 - alpha) * adjusted
            adjusted = adjusted / (np.sum(adjusted) + 1e-10)

        # 4. Vol targeting
        port_vol = np.sqrt(adjusted @ cov @ adjusted) * np.sqrt(252)
        if port_vol > self.max_portfolio_vol * 1.2:
            violations.append(
                f"PortVol={port_vol:.1%} > {self.max_portfolio_vol*1.2:.1%}"
            )
            adjusted = self.scale_to_vol_target(adjusted, cov)

        # 5. VaR check
        if returns is not None and len(returns) > 30:
            var = self.compute_var(adjusted, returns)
            if abs(var) > 0.05:  # 5% daily VaR limit
                violations.append(f"VaR(95%)={var:.2%} — exceeds 5% daily limit")

        return {
            "passed": len(violations) == 0,
            "violations": violations,
            "adjusted_weights": adjusted,
            "portfolio_vol": port_vol,
        }

    def check_position_limits(
        self, weights: np.ndarray, asset_names: List[str]
    ) -> List[str]:
        """Check if any position exceeds the limit."""
        violations = []
        for i, (w, name) in enumerate(zip(weights, asset_names)):
            if w > self.max_position_pct:
                violations.append(
                    f"Position limit: {name} = {w:.1%} > {self.max_position_pct:.1%}"
                )
        return violations

    def check_sector_limits(
        self, weights: np.ndarray, sectors: List[str]
    ) -> List[str]:
        """Check if any sector exceeds the limit."""
        violations = []
        sector_weights = {}
        for w, sector in zip(weights, sectors):
            sector_weights[sector] = sector_weights.get(sector, 0) + w

        for sector, total_w in sector_weights.items():
            if total_w > self.max_sector_pct:
                violations.append(
                    f"Sector limit: {sector} = {total_w:.1%} > {self.max_sector_pct:.1%}"
                )
        return violations

    def check_correlation_constraint(
        self,
        new_asset_returns: np.ndarray,
        existing_returns: pd.DataFrame,
    ) -> Tuple[bool, float]:
        """Check if a new asset is too correlated with existing portfolio.

        Returns
        -------
        (accepted: bool, avg_correlation: float)
        """
        if existing_returns.empty:
            return True, 0.0

        correlations = []
        for col in existing_returns.columns:
            overlap = min(len(new_asset_returns), len(existing_returns[col]))
            if overlap < 20:
                continue
            corr = np.corrcoef(
                new_asset_returns[-overlap:],
                existing_returns[col].values[-overlap:]
            )[0, 1]
            correlations.append(abs(corr))

        avg_corr = np.mean(correlations) if correlations else 0.0
        accepted = avg_corr < self.max_correlation

        return accepted, avg_corr

    def scale_to_vol_target(
        self,
        weights: np.ndarray,
        cov: np.ndarray,
        target_vol: Optional[float] = None,
    ) -> np.ndarray:
        """Scale portfolio leverage so annualized vol = target."""
        if target_vol is None:
            target_vol = self.max_portfolio_vol

        current_vol = np.sqrt(weights @ cov @ weights) * np.sqrt(252)
        if current_vol < 1e-10:
            return weights

        scale = target_vol / current_vol
        scale = min(scale, 1.0)  # Never increase beyond 100%

        return weights * scale

    def compute_var(
        self,
        weights: np.ndarray,
        returns: pd.DataFrame,
        confidence: Optional[float] = None,
    ) -> float:
        """Historical Value-at-Risk at given confidence level.

        Returns the worst expected daily loss at the confidence level.
        """
        if confidence is None:
            confidence = self.var_confidence

        # Compute portfolio returns
        port_returns = returns.values @ weights
        var = np.percentile(port_returns, (1 - confidence) * 100)
        return var

    def compute_cvar(
        self,
        weights: np.ndarray,
        returns: pd.DataFrame,
        confidence: Optional[float] = None,
    ) -> float:
        """Conditional VaR (Expected Shortfall).

        Average loss beyond VaR threshold.
        """
        if confidence is None:
            confidence = self.var_confidence

        port_returns = returns.values @ weights
        var = np.percentile(port_returns, (1 - confidence) * 100)
        cvar = np.mean(port_returns[port_returns <= var])
        return cvar

    def update_drawdown(self, portfolio_value: float):
        """Track drawdown state for emergency deleveraging."""
        if self.peak_value is None:
            self.peak_value = portfolio_value
        elif portfolio_value > self.peak_value:
            self.peak_value = portfolio_value

        self.current_drawdown = (
            (self.peak_value - portfolio_value) / (self.peak_value + 1e-10)
        )

    def emergency_deleverage(
        self, weights: np.ndarray, portfolio_value: float
    ) -> np.ndarray:
        """If drawdown exceeds max, reduce all positions by 50%.

        Returns adjusted weights.
        """
        self.update_drawdown(portfolio_value)

        if self.current_drawdown > self.max_drawdown:
            if not self.deleverage_active:
                logger.warning(
                    "EMERGENCY DELEVERAGE: DD=%.1f%% > %.1f%%. "
                    "Cutting all positions by 50%%.",
                    self.current_drawdown * 100, self.max_drawdown * 100,
                )
                self.deleverage_active = True
            return weights * 0.5
        else:
            if self.deleverage_active and self.current_drawdown < self.max_drawdown * 0.5:
                logger.info("Drawdown recovered. Re-enabling full positions.")
                self.deleverage_active = False
            return weights

    def _enforce_sector_limits(
        self, weights: np.ndarray, sectors: List[str]
    ) -> np.ndarray:
        """Reduce weights in over-allocated sectors."""
        adjusted = weights.copy()
        sector_weights = {}

        for i, sector in enumerate(sectors):
            sector_weights.setdefault(sector, []).append(i)

        for sector, indices in sector_weights.items():
            total = sum(adjusted[i] for i in indices)
            if total > self.max_sector_pct:
                scale = self.max_sector_pct / (total + 1e-10)
                for i in indices:
                    adjusted[i] *= scale

        # Renormalize
        adjusted = adjusted / (np.sum(adjusted) + 1e-10)
        return adjusted

    def print_risk_report(
        self,
        weights: np.ndarray,
        asset_names: List[str],
        sectors: List[str],
        cov: np.ndarray,
        returns: Optional[pd.DataFrame] = None,
    ):
        """Print formatted risk management report."""
        result = self.validate_portfolio(
            weights, asset_names, sectors, cov, returns
        )

        print(f"\n{'═'*60}")
        print(f"  RISK MANAGEMENT REPORT")
        print(f"{'═'*60}")

        if result["passed"]:
            print(f"  STATUS: ✅ ALL CHECKS PASSED")
        else:
            print(f"  STATUS: ⚠️  {len(result['violations'])} VIOLATION(S)")
            for v in result["violations"]:
                print(f"    - {v}")

        port_vol = result.get("portfolio_vol", 0)
        print(f"\n  Portfolio Vol (ann):  {port_vol:.1%}")
        print(f"  Max Drawdown Limit:  {self.max_drawdown:.1%}")
        print(f"  Current Drawdown:    {self.current_drawdown:.1%}")

        hhi = np.sum(weights ** 2)
        print(f"  HHI (concentration): {hhi:.3f} (limit: {self.max_herfindahl:.3f})")
        print(f"  Effective # bets:    {1/hhi:.1f}" if hhi > 0 else "")

        if returns is not None and len(returns) > 30:
            var = self.compute_var(weights, returns)
            cvar = self.compute_cvar(weights, returns)
            print(f"  VaR (95%, daily):    {var:.2%}")
            print(f"  CVaR (95%, daily):   {cvar:.2%}")

        print(f"{'═'*60}")
