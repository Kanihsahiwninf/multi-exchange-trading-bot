"""
live_trader.py -- Live Multi-Asset Trading Orchestrator
=========================================================
Orchestrates live (or paper) trading across multiple assets.

Loop:
    1. Fetch latest candles for all portfolio assets
    2. Compute features
    3. Get PPO action (target weights)
    4. Risk manager check
    5. Compute rebalance trades
    6. Execute (paper trade or simulate)
    7. Log everything
    8. Sleep until next bar close

Usage:
    python live_trader.py --portfolio portfolio.json --mode paper
"""

import time
import json
import os
import logging
import argparse
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from asset_config import ASSET_REGISTRY, get_cost_rate
from risk_manager import RiskManager
from rebalancer import Rebalancer
from execution_simulator import ExecutionSimulator

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


class LiveTrader:
    """Orchestrates live multi-asset trading."""

    def __init__(
        self,
        asset_names: List[str],
        model_path: str = "multi_asset_ppo.pth",
        initial_balance: float = 100000.0,
        paper_mode: bool = True,
        interval_seconds: int = 3600,      # 1 hour default
        buffer_size: int = 500,            # Historical bars to keep
    ):
        self.asset_names = asset_names
        self.n_assets = len(asset_names)
        self.model_path = model_path
        self.initial_balance = initial_balance
        self.paper_mode = paper_mode
        self.interval_seconds = interval_seconds
        self.buffer_size = buffer_size

        # State
        self.portfolio_value = initial_balance
        self.current_weights = np.zeros(self.n_assets)
        self.position_values = np.zeros(self.n_assets)

        # Components
        self.risk_manager = RiskManager()
        self.rebalancer = Rebalancer()
        self.execution_sim = ExecutionSimulator()

        # Data buffers per asset
        self.data_buffers: Dict[str, pd.DataFrame] = {}

        # Streamers per source
        self._streamers = {}

        # Trade log
        self.trade_log = []

        # Model (None until loaded)
        self.agent = None

        logger.info("LiveTrader initialized: %d assets, %s mode",
                     self.n_assets, "PAPER" if paper_mode else "LIVE")

    def _get_streamer(self, source: str):
        """Get or create a data streamer for a source."""
        if source not in self._streamers:
            if source == "coinbase":
                from coinbase_streamer import CoinbaseDataStreamer
                self._streamers[source] = CoinbaseDataStreamer()
            elif source == "kraken":
                from kraken_streamer import KrakenDataStreamer
                self._streamers[source] = KrakenDataStreamer()
            elif source == "yfinance":
                from yfinance_streamer import YFinanceStreamer
                self._streamers[source] = YFinanceStreamer()
        return self._streamers.get(source)

    def load_model(self):
        """Load the trained PPO model."""
        if os.path.exists(self.model_path):
            from multi_asset_ppo import MultiAssetPPOAgent
            # Determine dimensions from data buffers
            n_features = 20  # Default
            n_portfolio = self.n_assets + 3

            self.agent = MultiAssetPPOAgent(
                n_assets=self.n_assets,
                features_per_asset=n_features,
                n_portfolio_features=n_portfolio,
            )
            self.agent.load(self.model_path)
            self.agent.policy.eval()
            logger.info("Model loaded from %s", self.model_path)
        else:
            logger.warning("No model found at %s. Using random policy.", self.model_path)

    def fetch_latest_data(self) -> Dict[str, pd.DataFrame]:
        """Fetch latest candles for all portfolio assets."""
        updated = {}
        lookback_days = 30

        for name in self.asset_names:
            spec = ASSET_REGISTRY.get(name)
            if spec is None:
                logger.warning("Asset %s not in registry. Skipping.", name)
                continue

            streamer = self._get_streamer(spec.source)
            if streamer is None:
                continue

            try:
                start = (datetime.now(timezone.utc) - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")
                df = streamer.fetch_klines(
                    symbol=spec.symbol,
                    interval="1h",
                    start=start,
                )
                if not df.empty:
                    # Append to buffer
                    if name in self.data_buffers:
                        self.data_buffers[name] = pd.concat(
                            [self.data_buffers[name], df]
                        ).drop_duplicates(subset=["timestamp"]).tail(self.buffer_size)
                    else:
                        self.data_buffers[name] = df.tail(self.buffer_size)
                    updated[name] = self.data_buffers[name]
            except Exception as e:
                logger.error("Error fetching %s: %s", name, e)

        return updated

    def get_action(self, data: Dict[str, pd.DataFrame]) -> np.ndarray:
        """Get portfolio weights from the PPO agent."""
        if self.agent is None:
            # Random fallback
            weights = np.random.uniform(-0.1, 0.1, self.n_assets)
            return weights / (np.sum(np.abs(weights)) + 1e-10)

        # Build observation (simplified — full pipeline would use feature_engineer)
        obs_parts = []
        for name in self.asset_names:
            if name in data and len(data[name]) > 0:
                df = data[name]
                # Use last row's close-based features
                close = df['close'].values
                returns = np.diff(np.log(close + 1e-12))[-20:] if len(close) > 20 else np.zeros(20)
                obs_parts.append(returns[:20] if len(returns) >= 20 else np.pad(returns, (20 - len(returns), 0)))
            else:
                obs_parts.append(np.zeros(20))

        # Portfolio state
        dd = 0.0  # placeholder
        vol = 0.01
        time_frac = 0.5
        portfolio_state = np.concatenate([
            self.current_weights,
            [dd, vol, time_frac],
        ])
        obs_parts.append(portfolio_state)

        obs = np.concatenate(obs_parts).astype(np.float32)
        state_t = torch.FloatTensor(obs).unsqueeze(0)

        with torch.no_grad():
            action, _, _ = self.agent.policy.act(state_t)

        return action.numpy().flatten()

    def run_step(self):
        """Execute one trading step."""
        timestamp = datetime.now(timezone.utc)
        logger.info("─" * 50)
        logger.info("Step at %s", timestamp.strftime("%Y-%m-%d %H:%M:%S UTC"))

        # 1. Fetch data
        data = self.fetch_latest_data()
        if not data:
            logger.warning("No data fetched. Skipping step.")
            return

        # 2. Get target weights from model
        target_weights = self.get_action(data)
        logger.info("Target weights: %s",
                     {n: f"{w:.3f}" for n, w in zip(self.asset_names, target_weights)})

        # 3. Risk check
        sectors = [ASSET_REGISTRY.get(n, type("", (), {"sector": "unknown"})()).sector
                    for n in self.asset_names]
        # Dummy covariance for now
        cov = np.eye(self.n_assets) * 0.01
        risk_result = self.risk_manager.validate_portfolio(
            target_weights, self.asset_names, sectors, cov
        )
        if not risk_result["passed"]:
            logger.warning("Risk violations: %s", risk_result["violations"])
            target_weights = risk_result["adjusted_weights"]

        # 4. Check if rebalance needed
        should_rebal, reason = self.rebalancer.should_rebalance(
            self.current_weights, target_weights, pd.Timestamp(timestamp)
        )

        if should_rebal:
            logger.info("Rebalancing: %s", reason)

            # 5. Compute trades
            cost_rates = np.array([get_cost_rate(n) for n in self.asset_names])
            rebal_result = self.rebalancer.execute_rebalance(
                self.current_weights, target_weights,
                self.portfolio_value, self.asset_names,
                cost_rates, pd.Timestamp(timestamp),
            )

            # 6. Execute (paper)
            if self.paper_mode:
                self.current_weights = rebal_result["new_weights"]
                self.portfolio_value -= rebal_result["total_cost"]
                logger.info("Paper trade executed. Cost: $%.2f", rebal_result["total_cost"])
            else:
                logger.info("LIVE TRADING NOT IMPLEMENTED. Paper trade only.")
                self.current_weights = rebal_result["new_weights"]

            # Log trade
            self.trade_log.append({
                "timestamp": str(timestamp),
                "action": "rebalance",
                "reason": reason,
                "weights": target_weights.tolist(),
                "cost": rebal_result["total_cost"],
                "portfolio_value": self.portfolio_value,
            })
        else:
            logger.info("No rebalance needed. %s", reason)

        # 7. Update portfolio value based on returns
        for i, name in enumerate(self.asset_names):
            if name in data and len(data[name]) >= 2:
                prices = data[name]['close'].values
                r = prices[-1] / prices[-2] - 1 if len(prices) >= 2 else 0
                self.portfolio_value *= (1 + self.current_weights[i] * r)

        logger.info(f"Portfolio: ${self.portfolio_value:,.0f} | Weights: { {n: f'{w:.2f}' for n, w in zip(self.asset_names, self.current_weights)} }")

    def run(self, max_steps: Optional[int] = None):
        """Main trading loop."""
        logger.info("=" * 60)
        logger.info("  LIVE TRADER STARTED")
        logger.info("  Assets: %s", ', '.join(self.asset_names))
        logger.info("  Mode: %s", "PAPER" if self.paper_mode else "LIVE")
        logger.info("  Interval: %d seconds", self.interval_seconds)
        logger.info("=" * 60)

        self.load_model()

        step = 0
        try:
            while True:
                self.run_step()
                step += 1

                if max_steps and step >= max_steps:
                    logger.info("Reached max steps (%d). Stopping.", max_steps)
                    break

                logger.info("Sleeping %d seconds...", self.interval_seconds)
                time.sleep(self.interval_seconds)

        except KeyboardInterrupt:
            logger.info("Interrupted. Saving state...")

        # Save trade log
        if self.trade_log:
            log_path = "live_trade_log.json"
            with open(log_path, "w") as f:
                json.dump(self.trade_log, f, indent=2, default=str)
            logger.info("Trade log saved to %s (%d entries)", log_path, len(self.trade_log))

        logger.info(f"Final portfolio value: ${self.portfolio_value:,.0f}")


def main():
    parser = argparse.ArgumentParser(description="Live Multi-Asset Trader")
    parser.add_argument("--portfolio", type=str, default=None,
                        help="Path to portfolio JSON (from screen.py)")
    parser.add_argument("--assets", type=str, default=None,
                        help="Comma-separated asset symbols")
    parser.add_argument("--model", type=str, default="multi_asset_ppo.pth",
                        help="Path to trained model")
    parser.add_argument("--mode", type=str, default="paper",
                        choices=["paper", "live"])
    parser.add_argument("--interval", type=int, default=3600,
                        help="Trading interval in seconds (default: 3600 = 1h)")
    parser.add_argument("--balance", type=float, default=100000,
                        help="Initial balance")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="Max trading steps (None = indefinite)")
    args = parser.parse_args()

    # Determine assets
    if args.portfolio and os.path.exists(args.portfolio):
        with open(args.portfolio) as f:
            portfolio = json.load(f)
        asset_names = portfolio.get("assets", [])
    elif args.assets:
        asset_names = [a.strip() for a in args.assets.split(",")]
    else:
        asset_names = ["BTC-USD", "ETH-USD", "SOL-USD"]

    trader = LiveTrader(
        asset_names=asset_names,
        model_path=args.model,
        initial_balance=args.balance,
        paper_mode=(args.mode == "paper"),
        interval_seconds=args.interval,
    )
    trader.run(max_steps=args.max_steps)


if __name__ == "__main__":
    main()
