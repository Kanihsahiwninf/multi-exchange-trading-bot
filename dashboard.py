"""
dashboard.py -- Multi-Asset Performance Dashboard
====================================================
Comprehensive portfolio performance reporting.
Prints risk stats, attribution, and comparisons.

Usage:
    dashboard = PerformanceDashboard(results)
    dashboard.print_report()
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


class PerformanceDashboard:
    """Portfolio-level performance reporting and attribution."""

    def __init__(
        self,
        portfolio_values: np.ndarray,
        weight_history: np.ndarray,
        asset_names: List[str],
        asset_returns: Optional[np.ndarray] = None,   # T×N returns matrix
        benchmark_values: Optional[Dict[str, np.ndarray]] = None,
    ):
        self.portfolio_values = np.array(portfolio_values)
        self.weight_history = np.array(weight_history)
        self.asset_names = asset_names
        self.asset_returns = asset_returns
        self.benchmark_values = benchmark_values or {}
        self.n_assets = len(asset_names)

    def compute_metrics(self) -> Dict:
        """Compute comprehensive portfolio metrics."""
        values = self.portfolio_values
        returns = np.diff(values) / (values[:-1] + 1e-8)

        n_hours = len(returns)
        hours_per_year = 24 * 365

        total_return = (values[-1] / values[0]) - 1
        ann_return = (1 + total_return) ** (hours_per_year / max(n_hours, 1)) - 1
        ann_vol = np.std(returns) * np.sqrt(hours_per_year) if len(returns) > 1 else 0
        sharpe = (np.mean(returns) / (np.std(returns) + 1e-9)) * np.sqrt(hours_per_year)

        # Sortino
        neg = returns[returns < 0]
        sortino = (np.mean(returns) / (np.std(neg) + 1e-9)) * np.sqrt(hours_per_year) if len(neg) > 0 else 0

        # Drawdown
        cum_max = np.maximum.accumulate(values)
        drawdown = (values - cum_max) / (cum_max + 1e-8)
        max_dd = abs(np.min(drawdown))

        # Calmar
        calmar = ann_return / (max_dd + 1e-9)

        # Win rate
        win_rate = np.mean(returns > 0)
        profit_factor = abs(np.sum(returns[returns > 0])) / (abs(np.sum(returns[returns < 0])) + 1e-9)

        # Exposure
        exposures = np.sum(np.abs(self.weight_history), axis=1)
        avg_exposure = np.mean(exposures)

        # Concentration (HHI)
        hhis = []
        for w in self.weight_history:
            abs_w = np.abs(w)
            s = np.sum(abs_w)
            if s > 0.01:
                hhis.append(np.sum((abs_w / s) ** 2))
        avg_hhi = np.mean(hhis) if hhis else 1.0

        return {
            'Total Return': total_return,
            'Annual Return': ann_return,
            'Annual Volatility': ann_vol,
            'Sharpe Ratio': sharpe,
            'Sortino Ratio': sortino,
            'Calmar Ratio': calmar,
            'Max Drawdown': max_dd,
            'Win Rate': win_rate,
            'Profit Factor': profit_factor,
            'Final Value': values[-1],
            'Avg Exposure': avg_exposure,
            'Avg HHI': avg_hhi,
            'Effective N Bets': 1.0 / (avg_hhi + 1e-10),
        }

    def compute_attribution(self) -> pd.DataFrame:
        """Per-asset P&L attribution."""
        if self.asset_returns is None:
            return pd.DataFrame()

        T = min(len(self.weight_history) - 1, self.asset_returns.shape[0] - 1)
        contributions = np.zeros(self.n_assets)

        for t in range(T):
            if t < len(self.weight_history):
                w = self.weight_history[t]
                r = self.asset_returns[t + 1] if t + 1 < self.asset_returns.shape[0] else np.zeros(self.n_assets)
                contributions += w * r

        df = pd.DataFrame({
            'asset': self.asset_names,
            'total_contribution': contributions,
            'pct_of_pnl': contributions / (np.sum(np.abs(contributions)) + 1e-10) * 100,
            'avg_weight': np.mean(np.abs(self.weight_history), axis=0),
        })
        df = df.sort_values('total_contribution', ascending=False)
        return df

    def compute_benchmark_comparison(self) -> Dict[str, Dict]:
        """Compare portfolio against benchmarks."""
        results = {}

        # Equal weight benchmark
        if self.asset_returns is not None:
            n = self.asset_returns.shape[1]
            eq_weights = np.ones(n) / n
            eq_values = self._simulate_benchmark(eq_weights)
            if eq_values is not None:
                results['Equal Weight'] = self._metrics_from_values(eq_values)

        # Existing benchmarks
        for name, values in self.benchmark_values.items():
            results[name] = self._metrics_from_values(values)

        return results

    def _simulate_benchmark(self, weights: np.ndarray) -> Optional[np.ndarray]:
        """Simulate a static benchmark."""
        if self.asset_returns is None:
            return None

        T = self.asset_returns.shape[0]
        values = [self.portfolio_values[0]]
        v = values[0]

        for t in range(1, T):
            r = np.sum(weights * self.asset_returns[t])
            v *= (1 + r)
            values.append(v)

        return np.array(values)

    def _metrics_from_values(self, values: np.ndarray) -> Dict:
        """Quick metrics from value series."""
        returns = np.diff(values) / (values[:-1] + 1e-8)
        ann = np.sqrt(24 * 365)
        total_ret = (values[-1] / values[0]) - 1
        sharpe = (np.mean(returns) / (np.std(returns) + 1e-9)) * ann
        cum_max = np.maximum.accumulate(values)
        max_dd = abs(np.min((values - cum_max) / (cum_max + 1e-8)))

        return {
            'Total Return': total_ret,
            'Sharpe Ratio': sharpe,
            'Max Drawdown': max_dd,
            'Final Value': values[-1],
        }

    def print_report(self):
        """Print full performance report."""
        metrics = self.compute_metrics()
        attribution = self.compute_attribution()
        benchmarks = self.compute_benchmark_comparison()

        print(f"\n{'═'*70}")
        print(f"  PORTFOLIO PERFORMANCE REPORT")
        print(f"{'═'*70}")
        print(f"  Assets:          {self.n_assets}")
        print(f"  Bars:            {len(self.portfolio_values):,}")

        print(f"\n  {'Metric':<25} {'Value':>12}")
        print(f"  {'─'*40}")
        for k, v in metrics.items():
            if isinstance(v, float):
                if 'Return' in k or 'Drawdown' in k or 'Rate' in k or 'Exposure' in k:
                    print(f"  {k:<25} {v:>11.2%}")
                elif 'Value' in k:
                    print(f"  {k:<25} ${v:>10,.0f}")
                else:
                    print(f"  {k:<25} {v:>11.3f}")

        # Attribution
        if not attribution.empty:
            print(f"\n  {'─'*50}")
            print(f"  TOP CONTRIBUTORS")
            print(f"  {'─'*50}")
            for _, row in attribution.head(5).iterrows():
                print(f"  {row['asset']:<12}: {row['total_contribution']:>+8.4f} "
                      f"({row['pct_of_pnl']:>+5.1f}% of PnL) "
                      f"avg_wt={row['avg_weight']:>5.1%}")

        # Benchmark comparison
        if benchmarks:
            print(f"\n  {'─'*70}")
            print(f"  BENCHMARK COMPARISON")
            print(f"  {'─'*70}")
            print(f"  {'Strategy':<20} {'Return':>10} {'Sharpe':>8} {'MaxDD':>8}")
            print(f"  {'─'*50}")

            # Portfolio
            print(f"  {'PPO Portfolio':<20} {metrics['Total Return']:>+9.2%} "
                  f"{metrics['Sharpe Ratio']:>+7.3f} {metrics['Max Drawdown']:>7.2%}")

            for name, bm in benchmarks.items():
                print(f"  {name:<20} {bm['Total Return']:>+9.2%} "
                      f"{bm['Sharpe Ratio']:>+7.3f} {bm['Max Drawdown']:>7.2%}")

        print(f"\n{'═'*70}")
