"""
execution_simulator.py -- Realistic Order Execution
=====================================================
Models market impact, slippage, and realistic fill prices.

Models:
    - Fixed spread: bid-ask spread per asset
    - Linear impact: price moves proportional to order size
    - Square-root impact: Almgren-Chriss √(V/ADV) model
    - Random slippage: from historical trade data
"""

import numpy as np
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)


class ExecutionSimulator:
    """Realistic order execution with market impact modeling."""

    def __init__(
        self,
        default_spread_bps: float = 5.0,      # 5 bps bid-ask spread
        impact_coefficient: float = 0.1,        # Market impact coefficient
        random_slippage_std: float = 0.0001,   # Random slippage std
    ):
        self.default_spread_bps = default_spread_bps
        self.impact_coefficient = impact_coefficient
        self.random_slippage_std = random_slippage_std

    def simulate_fill(
        self,
        order_size_dollars: float,
        current_price: float,
        avg_daily_volume_dollars: float,
        model: str = "sqrt_impact",
        spread_bps: Optional[float] = None,
    ) -> Dict:
        """Simulate an order fill with realistic market impact.

        Parameters
        ----------
        order_size_dollars : Absolute dollar value of the order
        current_price : Current mid price
        avg_daily_volume_dollars : Average daily traded volume in dollars
        model : Impact model to use
        spread_bps : Override bid-ask spread (in basis points)

        Returns
        -------
        dict with: fill_price, slippage_pct, market_impact_pct, total_cost_pct
        """
        abs_size = abs(order_size_dollars)
        is_buy = order_size_dollars > 0

        if abs_size < 1:
            return {
                "fill_price": current_price,
                "slippage_pct": 0,
                "market_impact_pct": 0,
                "total_cost_pct": 0,
                "cost_dollars": 0,
            }

        # 1. Half spread cost (always paid)
        spread = (spread_bps or self.default_spread_bps) / 10000
        half_spread_cost = spread / 2

        # 2. Market impact
        if model == "linear":
            impact = self._linear_impact(abs_size, avg_daily_volume_dollars)
        elif model == "sqrt_impact":
            impact = self._sqrt_impact(abs_size, avg_daily_volume_dollars)
        else:
            impact = 0

        # 3. Random slippage
        slippage = abs(np.random.normal(0, self.random_slippage_std))

        # Total cost (as fraction of price)
        total_cost_pct = half_spread_cost + impact + slippage

        # Fill price
        if is_buy:
            fill_price = current_price * (1 + total_cost_pct)
        else:
            fill_price = current_price * (1 - total_cost_pct)

        cost_dollars = abs_size * total_cost_pct

        return {
            "fill_price": fill_price,
            "slippage_pct": slippage,
            "market_impact_pct": impact,
            "spread_cost_pct": half_spread_cost,
            "total_cost_pct": total_cost_pct,
            "cost_dollars": cost_dollars,
        }

    def _linear_impact(self, size: float, adv: float) -> float:
        """Linear market impact: impact ∝ V/ADV."""
        participation = size / (adv + 1e-10)
        return self.impact_coefficient * participation

    def _sqrt_impact(self, size: float, adv: float) -> float:
        """Square-root impact (Almgren-Chriss): impact ∝ √(V/ADV).

        This is the industry standard model for temporary market impact.
        """
        participation = size / (adv + 1e-10)
        return self.impact_coefficient * np.sqrt(participation)

    def compute_portfolio_execution_cost(
        self,
        trade_sizes: Dict[str, float],
        current_prices: Dict[str, float],
        adv_volumes: Dict[str, float],
        model: str = "sqrt_impact",
    ) -> Dict:
        """Compute total execution cost for a portfolio trade.

        Parameters
        ----------
        trade_sizes : Dict of asset → dollar trade size (signed)
        current_prices : Dict of asset → current price
        adv_volumes : Dict of asset → average daily volume in dollars

        Returns
        -------
        dict with per-asset costs and total
        """
        results = {}
        total_cost = 0

        for asset, size in trade_sizes.items():
            price = current_prices.get(asset, 100)
            adv = adv_volumes.get(asset, 1e6)

            fill_result = self.simulate_fill(
                size, price, adv, model=model
            )
            results[asset] = fill_result
            total_cost += fill_result["cost_dollars"]

        return {
            "per_asset": results,
            "total_cost_dollars": total_cost,
            "total_cost_bps": total_cost / (sum(abs(s) for s in trade_sizes.values()) + 1e-10) * 10000,
        }
