"""
rebalancer.py -- Portfolio Rebalancing Engine
===============================================
Decides when and how to rebalance the portfolio.

Strategies:
    - Threshold-based: rebalance when drift > threshold
    - Calendar-based: rebalance every N days
    - Minimum-turnover: compute smallest trades to reach target
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class Rebalancer:
    """Decides when and how to rebalance the portfolio."""

    def __init__(
        self,
        drift_threshold: float = 0.05,    # 5% drift triggers rebalance
        min_trade_size: float = 0.01,      # Ignore trades < 1% of portfolio
        calendar_days: int = 7,            # Rebalance at least every 7 days
    ):
        self.drift_threshold = drift_threshold
        self.min_trade_size = min_trade_size
        self.calendar_days = calendar_days
        self.last_rebalance_date = None

    def should_rebalance(
        self,
        current_weights: np.ndarray,
        target_weights: np.ndarray,
        current_date: Optional[pd.Timestamp] = None,
    ) -> Tuple[bool, str]:
        """Check if rebalancing is needed.

        Returns
        -------
        (should_rebalance: bool, reason: str)
        """
        # Threshold check
        max_drift = np.max(np.abs(current_weights - target_weights))
        if max_drift > self.drift_threshold:
            return True, f"Drift={max_drift:.1%} > threshold={self.drift_threshold:.1%}"

        # Calendar check
        if current_date and self.last_rebalance_date:
            days_since = (current_date - self.last_rebalance_date).days
            if days_since >= self.calendar_days:
                return True, f"{days_since} days since last rebalance"

        # Total drift check (L1 norm)
        total_drift = np.sum(np.abs(current_weights - target_weights))
        if total_drift > self.drift_threshold * 3:
            return True, f"Total drift={total_drift:.1%}"

        return False, "No rebalance needed"

    def compute_trades(
        self,
        current_weights: np.ndarray,
        target_weights: np.ndarray,
        portfolio_value: float,
        asset_names: List[str],
        cost_rates: Optional[np.ndarray] = None,
    ) -> Dict[str, Dict]:
        """Compute minimum-turnover trade list to reach target.

        Returns
        -------
        Dict mapping asset_name → {delta_weight, delta_dollars, direction, cost}
        """
        n = len(current_weights)
        deltas = target_weights - current_weights

        trades = {}
        total_turnover = 0
        total_cost = 0

        for i in range(n):
            delta = deltas[i]
            if abs(delta) < self.min_trade_size:
                continue

            dollar_amount = delta * portfolio_value
            direction = "BUY" if delta > 0 else "SELL"
            cost_rate = cost_rates[i] if cost_rates is not None else 0.0025
            cost = abs(dollar_amount) * cost_rate

            trades[asset_names[i]] = {
                "delta_weight": delta,
                "delta_dollars": dollar_amount,
                "direction": direction,
                "estimated_cost": cost,
                "current_weight": current_weights[i],
                "target_weight": target_weights[i],
            }

            total_turnover += abs(delta)
            total_cost += cost

        return {
            "trades": trades,
            "total_turnover": total_turnover,
            "total_cost": total_cost,
            "n_trades": len(trades),
        }

    def execute_rebalance(
        self,
        current_weights: np.ndarray,
        target_weights: np.ndarray,
        portfolio_value: float,
        asset_names: List[str],
        cost_rates: Optional[np.ndarray] = None,
        current_date: Optional[pd.Timestamp] = None,
    ) -> Dict:
        """Execute the rebalance and update state.

        Returns the trade plan and updated weights.
        """
        result = self.compute_trades(
            current_weights, target_weights, portfolio_value,
            asset_names, cost_rates,
        )

        # Apply trades → reach target (minus cost)
        new_weights = target_weights.copy()

        # Adjust for trading costs
        if result["total_cost"] > 0:
            cost_pct = result["total_cost"] / (portfolio_value + 1e-10)
            new_weights *= (1 - cost_pct)
            new_weights = new_weights / (np.sum(new_weights) + 1e-10)

        result["new_weights"] = new_weights

        # Update state
        if current_date:
            self.last_rebalance_date = current_date

        return result

    def print_trade_plan(self, result: Dict, portfolio_value: float):
        """Print formatted trade plan."""
        trades = result.get("trades", {})
        if not trades:
            print("  No trades needed.")
            return

        print(f"\n{'─'*70}")
        print(f"  REBALANCE TRADE PLAN")
        print(f"{'─'*70}")
        print(f"  {'Asset':<12} {'Direction':>9} {'Δ Weight':>10} "
              f"{'$ Amount':>12} {'Cost':>8}")
        print(f"{'─'*70}")

        for name, trade in trades.items():
            print(
                f"  {name:<12} {trade['direction']:>9} "
                f"{trade['delta_weight']:>+9.1%} "
                f"${trade['delta_dollars']:>+11,.0f} "
                f"${trade['estimated_cost']:>7,.0f}"
            )

        print(f"{'─'*70}")
        print(f"  Turnover:       {result['total_turnover']:.1%}")
        print(f"  Total Cost:     ${result['total_cost']:,.0f} "
              f"({result['total_cost']/portfolio_value:.3%})")
        print(f"  # Trades:       {result['n_trades']}")
        print(f"{'─'*70}")
