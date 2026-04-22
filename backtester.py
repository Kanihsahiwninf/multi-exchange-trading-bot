"""
backtester.py — Professional Backtesting Engine
=================================================
Full metrics suite, baseline comparisons, policy diagnostics, sanity checks.

Metrics: Sharpe, Sortino, Calmar, MaxDD, Annual Return, Volatility,
         Win Rate, Profit Factor, Avg Trade Duration, Exposure %

Baselines: Buy & Hold, Random, EMA Crossover

Diagnostics: Action distribution, exposure over time, holding time, trade frequency
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import torch
from typing import List, Dict, Optional
from collections import Counter


class Backtester:
    """
    Professional Backtesting Engine with baseline comparisons and diagnostics.
    """

    def __init__(self, initial_balance: float = 10000.0):
        self.initial_balance = initial_balance
        self.portfolio_values: List[float] = []
        self.timestamps = []
        self.actions: List[float] = []
        self.exposures: List[float] = []
        self.drawdowns: List[float] = []
        self.trade_log: List[Dict] = []
        self.prices: List[float] = []
        self.rewards: List[float] = []

    def run_backtest(self, env, agent) -> List[float]:
        """Run the trained agent on the environment and record performance."""
        state, _ = env.reset()
        done = False

        # Reset storage
        self.portfolio_values = [self.initial_balance]
        self.timestamps = []
        self.actions = []
        self.exposures = [0.0]
        self.drawdowns = [0.0]
        self.trade_log = []
        self.prices = []
        self.rewards = []

        # Record initial timestamp
        if hasattr(env.df, 'index') and hasattr(env.df.index[0], 'strftime'):
            self.timestamps = [env.df.index[0]]
        else:
            self.timestamps = [0]

        step = 0
        while not done:
            current_idx = env.current_step
            if hasattr(env.df, 'index') and current_idx < len(env.df.index):
                timestamp = env.df.index[current_idx]
            else:
                timestamp = step

            price = env.df.iloc[current_idx]['close']
            self.prices.append(price)

            # Select action (discrete: returns action_idx, log_prob, value)
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                try:
                    action, log_prob, value = agent.policy.act(state_tensor)
                    action_val = action.item()
                except ValueError:
                    # Fallback for old continuous API (4 return values)
                    action, log_prob, value, _ = agent.policy.act(state_tensor)
                    action_val = action.item()

            # Record pre-step state
            prev_exposure = getattr(env, 'current_exposure', getattr(env, 'current_position', 0))
            prev_val = env.portfolio_value

            # Step environment
            state, reward, terminated, truncated, info = env.step(action_val)
            done = terminated or truncated

            # Record
            self.portfolio_values.append(env.portfolio_value)
            self.timestamps.append(env.df.index[env.current_step] if hasattr(env.df.index[0], 'strftime') else step + 1)
            self.drawdowns.append(getattr(env, 'drawdown_pct', info.get('drawdown', 0)))
            self.actions.append(action_val)
            current_pos = getattr(env, 'current_exposure', getattr(env, 'current_position', 0))
            self.exposures.append(current_pos)
            self.rewards.append(reward)

            # Trade log
            current_pos = getattr(env, 'current_exposure', getattr(env, 'current_position', 0))
            if abs(current_pos - prev_exposure) > 0.01:
                self.trade_log.append({
                    'timestamp': timestamp,
                    'action_raw': action_val,
                    'prev_exposure': prev_exposure,
                    'new_exposure': current_pos,
                    'price': price,
                    'portfolio_value': env.portfolio_value,
                    'drawdown': info.get('drawdown', 0),
                })

            step += 1

        # Save trade log
        if self.trade_log:
            log_df = pd.DataFrame(self.trade_log)
            log_df.to_csv('trade_log.csv', index=False)
            print(f"Trade log saved ({len(self.trade_log)} trades)")

        return self.portfolio_values

    def calculate_metrics(self) -> Dict[str, float]:
        """Compute full professional metrics suite."""
        if len(self.portfolio_values) < 2:
            return {}

        values = np.array(self.portfolio_values)
        returns = np.diff(values) / (values[:-1] + 1e-8)

        # Total Return
        total_return = (values[-1] / values[0]) - 1

        # Annualized Return (assuming hourly data)
        n_hours = len(returns)
        hours_per_year = 24 * 365
        if n_hours > 0:
            ann_return = (1 + total_return) ** (hours_per_year / n_hours) - 1
        else:
            ann_return = 0.0

        # Annualized Volatility
        ann_vol = np.std(returns) * np.sqrt(hours_per_year) if len(returns) > 1 else 0.0

        # Sharpe Ratio
        sharpe = (np.mean(returns) / (np.std(returns) + 1e-9)) * np.sqrt(hours_per_year) if len(returns) > 1 else 0.0

        # Sortino Ratio
        downside_returns = returns[returns < 0]
        if len(downside_returns) > 1:
            downside_std = np.std(downside_returns) * np.sqrt(hours_per_year)
            sortino = ann_return / (downside_std + 1e-9)
        else:
            sortino = 0.0

        # Max Drawdown
        cum_max = np.maximum.accumulate(values)
        drawdown = (values - cum_max) / (cum_max + 1e-8)
        max_drawdown = abs(np.min(drawdown))

        # Calmar Ratio
        calmar = ann_return / (max_drawdown + 1e-9)

        # Win Rate & Profit Factor (per-step)
        wins = returns[returns > 0]
        losses = returns[returns < 0]
        win_rate = len(wins) / (len(returns) + 1e-9) if len(returns) > 0 else 0.0
        gross_profit = np.sum(wins) if len(wins) > 0 else 0.0
        gross_loss = abs(np.sum(losses)) if len(losses) > 0 else 0.0
        profit_factor = gross_profit / (gross_loss + 1e-9)

        # Trade-level metrics
        avg_trade_duration = n_hours / max(len(self.trade_log), 1)
        trade_frequency = len(self.trade_log) / max(n_hours / 24, 1)  # trades per day

        # Exposure stats
        exposures = np.array(self.exposures)
        avg_exposure = np.mean(np.abs(exposures))
        pct_invested = (np.abs(exposures) > 0.05).mean()  # fraction, not %

        return {
            'Total Return': total_return,
            'Annual Return': ann_return,
            'Annual Volatility': ann_vol,
            'Sharpe Ratio': sharpe,
            'Sortino Ratio': sortino,
            'Calmar Ratio': calmar,
            'Max Drawdown': max_drawdown,
            'Win Rate': win_rate,
            'Profit Factor': profit_factor,
            'Final Value': values[-1],
            'Avg Trade Duration (h)': avg_trade_duration,
            'Trades/Day': trade_frequency,
            'Avg Exposure': avg_exposure,
            'Exposure %': pct_invested,
        }

    def calculate_baseline_buyhold(self) -> Dict[str, float]:
        """Calculate Buy & Hold benchmark."""
        if not self.prices or len(self.prices) < 2:
            return {}

        prices = np.array(self.prices)
        initial_shares = self.initial_balance / prices[0]
        values = initial_shares * prices

        # Pad to match portfolio length
        values = np.concatenate([[self.initial_balance], values])

        returns = np.diff(values) / (values[:-1] + 1e-8)
        total_return = (values[-1] / values[0]) - 1
        hours_per_year = 24 * 365
        n_hours = len(returns)
        ann_return = (1 + total_return) ** (hours_per_year / max(n_hours, 1)) - 1

        ann_vol = np.std(returns) * np.sqrt(hours_per_year) if len(returns) > 1 else 0.0
        sharpe = (np.mean(returns) / (np.std(returns) + 1e-9)) * np.sqrt(hours_per_year) if len(returns) > 1 else 0.0

        cum_max = np.maximum.accumulate(values)
        max_dd = abs(np.min((values - cum_max) / (cum_max + 1e-8)))

        return {
            'Total Return': total_return,
            'Annual Return': ann_return,
            'Sharpe Ratio': sharpe,
            'Max Drawdown': max_dd,
            'Final Value': values[-1],
        }

    def calculate_baseline_random(self, n_simulations: int = 100) -> Dict[str, float]:
        """Calculate Random strategy benchmark (averaged over n simulations)."""
        if not self.prices or len(self.prices) < 2:
            return {}

        prices = np.array(self.prices)
        hours_per_year = 24 * 365
        sharpes = []
        returns_all = []
        max_dds = []

        rng = np.random.RandomState(42)
        for _ in range(n_simulations):
            # Random exposures in [-1, 1]
            random_actions = rng.uniform(-1, 1, len(prices))
            value = self.initial_balance
            values = [value]

            for i in range(len(prices) - 1):
                ret = (prices[i + 1] / prices[i] - 1) * random_actions[i]
                value *= (1 + ret - 0.0006 * abs(random_actions[i] - (random_actions[i-1] if i > 0 else 0)))
                values.append(value)

            values = np.array(values)
            rets = np.diff(values) / (values[:-1] + 1e-8)
            total_ret = (values[-1] / values[0]) - 1
            returns_all.append(total_ret)

            sharpe = (np.mean(rets) / (np.std(rets) + 1e-9)) * np.sqrt(hours_per_year) if len(rets) > 1 else 0.0
            sharpes.append(sharpe)

            cum_max = np.maximum.accumulate(values)
            max_dd = abs(np.min((values - cum_max) / (cum_max + 1e-8)))
            max_dds.append(max_dd)

        return {
            'Total Return': np.mean(returns_all),
            'Sharpe Ratio': np.mean(sharpes),
            'Max Drawdown': np.mean(max_dds),
        }

    def calculate_baseline_ema_crossover(self, fast: int = 12, slow: int = 26) -> Dict[str, float]:
        """Calculate EMA crossover benchmark."""
        if not self.prices or len(self.prices) < slow + 1:
            return {}

        prices = pd.Series(self.prices)
        ema_fast = prices.ewm(span=fast, adjust=False).mean()
        ema_slow = prices.ewm(span=slow, adjust=False).mean()

        # Signal: +1 when fast > slow, -1 when fast < slow
        signal = np.where(ema_fast > ema_slow, 1.0, -1.0)

        value = self.initial_balance
        values = [value]
        for i in range(len(prices) - 1):
            ret = (prices.iloc[i + 1] / prices.iloc[i] - 1) * signal[i]
            # Subtract fees on signal changes
            fee = 0.0006 if (i > 0 and signal[i] != signal[i-1]) else 0.0
            value *= (1 + ret - fee)
            values.append(value)

        values = np.array(values)
        returns = np.diff(values) / (values[:-1] + 1e-8)
        total_return = (values[-1] / values[0]) - 1
        hours_per_year = 24 * 365
        n_hours = len(returns)
        ann_return = (1 + total_return) ** (hours_per_year / max(n_hours, 1)) - 1

        sharpe = (np.mean(returns) / (np.std(returns) + 1e-9)) * np.sqrt(hours_per_year) if len(returns) > 1 else 0.0

        cum_max = np.maximum.accumulate(values)
        max_dd = abs(np.min((values - cum_max) / (cum_max + 1e-8)))

        return {
            'Total Return': total_return,
            'Annual Return': ann_return,
            'Sharpe Ratio': sharpe,
            'Max Drawdown': max_dd,
            'Final Value': values[-1],
        }

    def run_sanity_checks(self) -> List[str]:
        """Run sanity checks on the backtest results."""
        warnings = []

        metrics = self.calculate_metrics()
        if not metrics:
            return ['No metrics available']

        # MaxDD always exactly 30%
        if abs(metrics.get('Max Drawdown', 0) - 0.30) < 0.005:
            warnings.append("⚠ MaxDD is exactly ~30% — likely always hitting drawdown cap")

        # Overtrading
        if metrics.get('Trades/Day', 0) > 20:
            warnings.append(f"⚠ Overtrading: {metrics['Trades/Day']:.1f} trades/day")

        # Action distribution check
        if self.actions:
            actions = np.array(self.actions)
            action_std = np.std(actions)
            if action_std < 0.1:
                warnings.append(f"⚠ Actions nearly constant (std={action_std:.4f}) — policy may have collapsed")
            if abs(np.mean(actions)) < 0.05 and action_std < 0.3:
                warnings.append("⚠ Actions near zero with low variance — agent learned to stay flat")

        # Exposure check
        if self.exposures:
            avg_exposure = np.mean(np.abs(self.exposures))
            if avg_exposure < 0.05:
                warnings.append(f"⚠ Average exposure only {avg_exposure:.2%} — agent barely trades")

        # Portfolio volatility vs price volatility
        if self.prices and len(self.prices) > 10:
            port_returns = np.diff(self.portfolio_values) / (np.array(self.portfolio_values[:-1]) + 1e-8)
            price_returns = np.diff(self.prices) / (np.array(self.prices[:-1]) + 1e-8)
            port_vol = np.std(port_returns)
            price_vol = np.std(price_returns)
            if port_vol > price_vol * 2:
                warnings.append(f"⚠ Portfolio vol ({port_vol:.4f}) > 2x price vol ({price_vol:.4f}) — over-leveraged")

        return warnings

    def print_comparison(self):
        """Print side-by-side comparison of agent vs baselines."""
        agent = self.calculate_metrics()
        bh = self.calculate_baseline_buyhold()
        rand = self.calculate_baseline_random()
        ema = self.calculate_baseline_ema_crossover()

        print("\n" + "═" * 70)
        print("  STRATEGY COMPARISON")
        print("═" * 70)
        header = f"{'Metric':<25} {'PPO Agent':>12} {'Buy & Hold':>12} {'Random':>12} {'EMA Cross':>12}"
        print(header)
        print("─" * 70)

        for metric in ['Total Return', 'Sharpe Ratio', 'Max Drawdown']:
            vals = [
                agent.get(metric, 0),
                bh.get(metric, 0),
                rand.get(metric, 0),
                ema.get(metric, 0),
            ]
            if 'Drawdown' in metric:
                line = f"{metric:<25} {vals[0]:>11.2%} {vals[1]:>11.2%} {vals[2]:>11.2%} {vals[3]:>11.2%}"
            else:
                line = f"{metric:<25} {vals[0]:>11.4f} {vals[1]:>11.4f} {vals[2]:>11.4f} {vals[3]:>11.4f}"
            print(line)

        print("═" * 70)

        # Winner declaration
        if agent.get('Sharpe Ratio', 0) > bh.get('Sharpe Ratio', 0):
            print("  ✅ PPO Agent beats Buy & Hold on Sharpe")
        else:
            print("  ❌ PPO Agent underperforms Buy & Hold on Sharpe")

        if agent.get('Sharpe Ratio', 0) > ema.get('Sharpe Ratio', 0):
            print("  ✅ PPO Agent beats EMA Crossover on Sharpe")
        else:
            print("  ❌ PPO Agent underperforms EMA Crossover on Sharpe")

        if agent.get('Max Drawdown', 1) < bh.get('Max Drawdown', 1):
            print("  ✅ PPO Agent has lower drawdown than Buy & Hold")
        else:
            print("  ❌ PPO Agent has higher drawdown than Buy & Hold")

        print("═" * 70 + "\n")

    def plot_results(self, save_path: str = "backtest_result.png"):
        """Multi-panel plot: equity, drawdown, exposure, action distribution."""
        if len(self.portfolio_values) < 2:
            print("No results to plot.")
            return

        fig, axes = plt.subplots(4, 1, figsize=(14, 16),
                                  gridspec_kw={'height_ratios': [3, 1, 1, 1]})
        fig.suptitle('Professional Backtest Report', fontsize=14, fontweight='bold')

        x = range(len(self.portfolio_values))

        # ── Panel 1: Equity Curve ──────────────────────────
        ax1 = axes[0]
        ax1.plot(x, self.portfolio_values, label='PPO Agent', color='#2196F3', linewidth=1.5)

        # Buy & Hold overlay
        if self.prices:
            initial_shares = self.initial_balance / self.prices[0]
            bh_values = [self.initial_balance] + [initial_shares * p for p in self.prices]
            bh_values = bh_values[:len(self.portfolio_values)]  # trim
            ax1.plot(range(len(bh_values)), bh_values, label='Buy & Hold',
                     color='#FF9800', linewidth=1, linestyle='--', alpha=0.7)

        ax1.axhline(y=self.initial_balance, color='gray', linestyle=':', alpha=0.5)
        ax1.set_title('Equity Curve')
        ax1.set_ylabel('Portfolio Value ($)')
        ax1.legend(loc='upper left')
        ax1.grid(True, alpha=0.3)

        # ── Panel 2: Drawdown ──────────────────────────────
        ax2 = axes[1]
        dd_x = range(len(self.drawdowns))
        ax2.fill_between(dd_x, 0, [-d for d in self.drawdowns],
                         color='#F44336', alpha=0.3)
        ax2.plot(dd_x, [-d for d in self.drawdowns], color='#F44336', linewidth=0.8)
        ax2.axhline(y=-0.30, color='red', linestyle='--', alpha=0.5, label='30% DD Cap')
        ax2.set_title('Drawdown')
        ax2.set_ylabel('Drawdown')
        ax2.legend(loc='lower left', fontsize=8)
        ax2.grid(True, alpha=0.3)

        # ── Panel 3: Exposure Over Time ────────────────────
        ax3 = axes[2]
        exp_x = range(len(self.exposures))
        colors = ['#4CAF50' if e > 0 else '#F44336' if e < 0 else '#9E9E9E' for e in self.exposures]
        ax3.bar(exp_x, self.exposures, color=colors, width=1.0, alpha=0.6)
        ax3.axhline(y=0, color='gray', linewidth=0.5)
        ax3.set_title('Position Exposure')
        ax3.set_ylabel('Exposure [-1, 1]')
        ax3.set_ylim(-1.1, 1.1)
        ax3.grid(True, alpha=0.3)

        # ── Panel 4: Action Distribution ───────────────────
        ax4 = axes[3]
        if self.actions:
            ax4.hist(self.actions, bins=50, color='#673AB7', alpha=0.7, edgecolor='white')
            ax4.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
            ax4.set_title(f'Action Distribution (mean={np.mean(self.actions):.3f}, std={np.std(self.actions):.3f})')
        else:
            ax4.text(0.5, 0.5, 'No actions recorded', ha='center', va='center')
        ax4.set_xlabel('Action Value')
        ax4.set_ylabel('Frequency')
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        plt.close()
