"""
momentum_baseline.py -- Rule-Based Momentum Baseline (NO RL)
=============================================================
MUST-DO diagnostic: if simple momentum doesn't work, RL never will.

Strategy:
    if mom_24h > 0: long  (+1)
    if mom_24h < 0: short (-1)
    else: flat (0)

Tests multiple horizons: 1h, 4h, 24h, 7d.
Same cost model as PPO environment for fair comparison.
"""

import numpy as np
import pandas as pd
import sys


def run_momentum_strategy(prices, horizon_bars, cost_rate=0.0025, label=""):
    """Run a single momentum strategy and return metrics."""
    n = len(prices)
    if n < horizon_bars * 2:
        return None

    # Compute momentum signal (lagged — no lookahead)
    signal = np.zeros(n)
    for t in range(horizon_bars, n):
        mom = prices[t - 1] / prices[t - 1 - horizon_bars] - 1.0
        if mom > 0:
            signal[t] = 1.0  # long
        elif mom < 0:
            signal[t] = -1.0  # short
        else:
            signal[t] = 0.0  # flat

    # Simulate portfolio
    portfolio = 10000.0
    peak = portfolio
    values = [portfolio]
    trade_count = 0
    prev_pos = 0.0

    for t in range(1, n):
        r_t = prices[t] / prices[t - 1] - 1.0
        pos = signal[t]
        pos_change = abs(pos - prev_pos)

        cost = pos_change * cost_rate
        growth = 1.0 + prev_pos * r_t - cost
        growth = max(growth, 0.01)  # floor at 1%

        portfolio *= growth
        if portfolio > peak:
            peak = portfolio
        values.append(portfolio)

        if pos != prev_pos:
            trade_count += 1
        prev_pos = pos

    values = np.array(values)
    returns = np.diff(values) / (values[:-1] + 1e-8)

    total_return = values[-1] / values[0] - 1
    ann_factor = np.sqrt(24 * 365)  # hourly bars
    mean_ret = np.mean(returns)
    std_ret = np.std(returns) + 1e-9
    sharpe = (mean_ret / std_ret) * ann_factor

    # Sortino
    neg_rets = returns[returns < 0]
    sortino_denom = np.std(neg_rets) + 1e-9 if len(neg_rets) > 0 else 1e-9
    sortino = (mean_ret / sortino_denom) * ann_factor

    # Max drawdown
    cum_max = np.maximum.accumulate(values)
    drawdown = (values - cum_max) / (cum_max + 1e-8)
    max_dd = abs(np.min(drawdown))

    # Trade stats
    n_days = max(n / 24.0, 1.0)
    trades_per_day = trade_count / n_days

    # Exposure
    exposure = np.mean(np.abs(signal))

    return {
        'horizon': label,
        'total_return': total_return,
        'sharpe': sharpe,
        'sortino': sortino,
        'max_drawdown': max_dd,
        'trades_per_day': trades_per_day,
        'exposure': exposure,
        'trade_count': trade_count,
        'final_value': values[-1],
        'values': values,
    }


def run_buy_and_hold(prices):
    """Buy & Hold baseline."""
    initial = 10000.0
    shares = initial / prices[0]
    values = shares * prices
    returns = np.diff(values) / (values[:-1] + 1e-8)

    total_return = values[-1] / values[0] - 1
    ann_factor = np.sqrt(24 * 365)
    sharpe = (np.mean(returns) / (np.std(returns) + 1e-9)) * ann_factor

    cum_max = np.maximum.accumulate(values)
    max_dd = abs(np.min((values - cum_max) / (cum_max + 1e-8)))

    return {
        'horizon': 'Buy&Hold',
        'total_return': total_return,
        'sharpe': sharpe,
        'sortino': 0.0,
        'max_drawdown': max_dd,
        'trades_per_day': 0.0,
        'exposure': 1.0,
        'trade_count': 1,
        'final_value': values[-1],
        'values': values,
    }


def run_mean_reversion_strategy(prices, lookback=24, cost_rate=0.0025):
    """Mean reversion: buy when below rolling mean, sell when above."""
    n = len(prices)
    if n < lookback * 2:
        return None

    # Rolling z-score
    signal = np.zeros(n)
    for t in range(lookback, n):
        window = prices[t - lookback:t]
        mean_p = np.mean(window)
        std_p = np.std(window) + 1e-8
        z = (prices[t - 1] - mean_p) / std_p

        if z < -1.0:
            signal[t] = 1.0   # oversold → buy
        elif z > 1.0:
            signal[t] = -1.0  # overbought → sell
        else:
            signal[t] = 0.0

    # Simulate
    portfolio = 10000.0
    peak = portfolio
    values = [portfolio]
    trade_count = 0
    prev_pos = 0.0

    for t in range(1, n):
        r_t = prices[t] / prices[t - 1] - 1.0
        pos = signal[t]
        pos_change = abs(pos - prev_pos)
        cost = pos_change * cost_rate
        growth = 1.0 + prev_pos * r_t - cost
        growth = max(growth, 0.01)
        portfolio *= growth
        if portfolio > peak:
            peak = portfolio
        values.append(portfolio)
        if pos != prev_pos:
            trade_count += 1
        prev_pos = pos

    values = np.array(values)
    returns = np.diff(values) / (values[:-1] + 1e-8)
    total_return = values[-1] / values[0] - 1
    ann_factor = np.sqrt(24 * 365)
    sharpe = (np.mean(returns) / (np.std(returns) + 1e-9)) * ann_factor

    cum_max = np.maximum.accumulate(values)
    max_dd = abs(np.min((values - cum_max) / (cum_max + 1e-8)))

    n_days = max(n / 24.0, 1.0)
    return {
        'horizon': 'MeanRev24h',
        'total_return': total_return,
        'sharpe': sharpe,
        'sortino': 0.0,
        'max_drawdown': max_dd,
        'trades_per_day': trade_count / n_days,
        'exposure': np.mean(np.abs(signal)),
        'trade_count': trade_count,
        'final_value': values[-1],
        'values': values,
    }


def run_momentum_baseline(df, cost_rate=0.0025):
    """Main entry point — run all baseline strategies and compare."""
    print("\n" + "=" * 80)
    print("  MOMENTUM BASELINE TEST — NO RL, PURE RULES")
    print("  If these don't work, RL will NEVER work.")
    print("=" * 80)

    # Get close prices
    if 'close' not in df.columns:
        print("  ERROR: 'close' column not found.")
        return

    prices = df['close'].values.astype(np.float64)
    print(f"\n  Data: {len(prices):,} bars")
    print(f"  Price: ${prices[0]:,.2f} -> ${prices[-1]:,.2f} ({(prices[-1]/prices[0]-1)*100:+.1f}%)")
    print(f"  Period: ~{len(prices)/24:.0f} days ({len(prices)/24/30:.1f} months)")
    print(f"  Cost: {cost_rate*100:.3f}% per trade")

    # Strategies to test
    horizons = {
        'Mom_1h': 1,
        'Mom_4h': 4,
        'Mom_24h': 24,
        'Mom_7d': 168,
    }

    results = []

    # Momentum strategies
    for label, h in horizons.items():
        r = run_momentum_strategy(prices, h, cost_rate, label)
        if r:
            results.append(r)

    # Mean reversion
    mr = run_mean_reversion_strategy(prices, lookback=24, cost_rate=cost_rate)
    if mr:
        results.append(mr)

    # Buy & Hold
    bh = run_buy_and_hold(prices)
    results.append(bh)

    # Print comparison table
    print(f"\n{'─'*95}")
    print(f"  {'Strategy':<14} {'Return':>9} {'Sharpe':>8} {'Sortino':>8} "
          f"{'MaxDD':>8} {'Tr/Day':>7} {'Exp%':>6} {'Final$':>10}")
    print(f"{'─'*95}")

    best_sharpe = -999
    best_label = ""

    for r in results:
        line = (
            f"  {r['horizon']:<14} "
            f"{r['total_return']:>+8.2%} "
            f"{r['sharpe']:>+8.3f} "
            f"{r['sortino']:>+8.3f} "
            f"{r['max_drawdown']:>7.2%} "
            f"{r['trades_per_day']:>7.1f} "
            f"{r['exposure']:>5.1%} "
            f"${r['final_value']:>9,.0f}"
        )
        marker = ""
        if r['sharpe'] > best_sharpe:
            best_sharpe = r['sharpe']
            best_label = r['horizon']
            marker = " ← best"
        print(line + marker)

    print(f"{'─'*95}")

    # Diagnosis
    print(f"\n  BEST STRATEGY: {best_label} (Sharpe={best_sharpe:+.3f})")

    has_edge = any(r['sharpe'] > 0.3 and r['horizon'] != 'Buy&Hold' for r in results)

    if has_edge:
        print("\n  ✅ TRADABLE EDGE EXISTS")
        print("  Simple rules produce positive Sharpe → RL can improve on this.")
        positive = [r for r in results if r['sharpe'] > 0 and r['horizon'] != 'Buy&Hold']
        if positive:
            best_rule = max(positive, key=lambda x: x['sharpe'])
            print(f"  Best rule-based: {best_rule['horizon']} → Sharpe={best_rule['sharpe']:+.3f}")
            print(f"  This is the FLOOR that PPO must beat.")
    else:
        print("\n  ❌ NO TRADABLE EDGE FOUND")
        print("  Simple momentum and mean-reversion don't work at this resolution.")
        print("  Options:")
        print("    1. Try longer timeframe (4H, daily)")
        print("    2. Try different asset (check IC across crypto)")
        print("    3. Reduce cost assumption (current: {:.3f}%)".format(cost_rate * 100))
        print("    4. Accept that this market segment has no exploitable edge")

    # Breakeven cost analysis
    print(f"\n  {'─'*60}")
    print(f"  BREAKEVEN COST ANALYSIS")
    print(f"  {'─'*60}")
    for r in results:
        if r['horizon'] == 'Buy&Hold':
            continue
        if r['trades_per_day'] > 0.01 and r['total_return'] != 0:
            # Find cost where strategy breaks even
            # Rough: if we remove costs, what would Sharpe be?
            est_cost_drag = r['trades_per_day'] * cost_rate * 2  # per day
            est_gross_alpha = r['total_return'] / max(len(prices) / 24 / 365, 0.01)
            breakeven = est_gross_alpha / max(r['trades_per_day'] * 2, 0.01)
            print(f"  {r['horizon']:<14}: breakeven cost ≈ {abs(breakeven)*100:.4f}%  "
                  f"(current: {cost_rate*100:.3f}%)")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    # Standalone usage
    import os

    data_paths = [
        "data/processed/features_data.csv",
        "data/processed/cleaned_data.csv",
        "processed_data.csv",
        "test_sample.csv",
    ]

    for p in data_paths:
        if os.path.exists(p):
            print(f"Using: {p}")
            df = pd.read_csv(p)
            if 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                df.set_index('timestamp', inplace=True)
            run_momentum_baseline(df)
            break
    else:
        print("No data file found. Provide a CSV with 'close' column.")
