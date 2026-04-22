"""
horizon_analysis.py -- IC Decay Curve Across Trading Horizons
==============================================================
No RL. No PPO. Pure signal analysis.

For each horizon N in [1h, 2h, 4h, 8h, 12h, 24h, 48h, 168h]:
  1. Compute forward return: fwd_ret = close[t+N] / close[t] - 1
  2. Compute momentum signal: mom = close[t] / close[t-N] - 1
  3. Compute Spearman IC = rank_corr(signal, fwd_return)
  4. Compute turnover-adjusted alpha = IC * sigma_N - cost * trades_per_bar
  5. Find optimal horizon where alpha is maximized.
"""

import sys
import io
import os

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
from scipy import stats


def compute_ic_for_horizon(prices, horizon_bars, cost_rate=0.0025):
    """
    Compute IC and turnover-adjusted alpha for a given horizon.

    Parameters:
        prices: 1D array of close prices (hourly)
        horizon_bars: number of bars for forward return and signal lookback
        cost_rate: cost per trade (one-way)

    Returns:
        dict with IC, IC_std, IC_t, alpha, expected_return, cost_drag, etc.
    """
    n = len(prices)

    # Forward return at this horizon
    fwd_ret = np.zeros(n)
    for t in range(n - horizon_bars):
        fwd_ret[t] = prices[t + horizon_bars] / prices[t] - 1.0

    # Momentum signal at this horizon (lagged -- no lookahead)
    mom_signal = np.zeros(n)
    for t in range(horizon_bars, n):
        mom_signal[t] = prices[t] / prices[t - horizon_bars] - 1.0

    # Only compute IC where both signal and forward return are valid
    valid_start = horizon_bars
    valid_end = n - horizon_bars
    if valid_end - valid_start < 100:
        return None

    signal = mom_signal[valid_start:valid_end]
    fwd = fwd_ret[valid_start:valid_end]

    # Remove any NaN/inf
    mask = np.isfinite(signal) & np.isfinite(fwd)
    signal = signal[mask]
    fwd = fwd[mask]

    if len(signal) < 100:
        return None

    # Full-sample Spearman IC
    ic_spearman, p_value = stats.spearmanr(signal, fwd)

    # Rolling IC (500-bar windows) for IC stability
    window = min(500, len(signal) // 5)
    rolling_ics = []
    for start in range(0, len(signal) - window, window // 2):
        end = start + window
        s = signal[start:end]
        f = fwd[start:end]
        if len(s) > 20:
            ic_i, _ = stats.spearmanr(s, f)
            if np.isfinite(ic_i):
                rolling_ics.append(ic_i)

    rolling_ics = np.array(rolling_ics)
    ic_mean = np.mean(rolling_ics) if len(rolling_ics) > 0 else ic_spearman
    ic_std = np.std(rolling_ics) if len(rolling_ics) > 1 else 0
    ic_ir = ic_mean / (ic_std + 1e-10)  # IC Information Ratio

    # Sigma at this horizon (std of returns)
    horizon_returns = []
    for t in range(0, n - horizon_bars, horizon_bars):
        r = prices[t + horizon_bars] / prices[t] - 1.0
        horizon_returns.append(r)
    sigma_h = np.std(horizon_returns) if len(horizon_returns) > 5 else 0.01

    # Expected return from signal
    # alpha approx = IC * sigma(cross_section) -- simplified for single asset
    expected_return_per_trade = abs(ic_mean) * sigma_h

    # Trades per day at this horizon
    # If we trade every N bars and each bar is 1h, trades/day = 24/N
    # But with min-hold, effective trades are fewer. Assume ~50% signal changes.
    effective_trades_per_day = min(24.0 / horizon_bars, 8.0) * 0.5

    # Cost drag per day
    cost_drag_per_day = effective_trades_per_day * cost_rate * 2  # *2 for reversals

    # Expected alpha per day from signal
    bars_per_day = 24.0 / horizon_bars
    alpha_per_day = expected_return_per_trade * bars_per_day

    # Net alpha
    net_alpha_per_day = alpha_per_day - cost_drag_per_day

    # Annualized
    ann_factor = 365
    net_alpha_annual = net_alpha_per_day * ann_factor
    est_sharpe = (net_alpha_per_day / (sigma_h / np.sqrt(bars_per_day) + 1e-10)) * np.sqrt(ann_factor)

    return {
        'horizon_bars': horizon_bars,
        'horizon_label': format_horizon(horizon_bars),
        'n_samples': len(signal),
        'ic_full': ic_spearman,
        'ic_rolling_mean': ic_mean,
        'ic_rolling_std': ic_std,
        'ic_ir': ic_ir,
        'ic_pvalue': p_value,
        'sigma_h': sigma_h,
        'expected_ret_per_trade': expected_return_per_trade,
        'eff_trades_per_day': effective_trades_per_day,
        'alpha_per_day': alpha_per_day,
        'cost_per_day': cost_drag_per_day,
        'net_alpha_per_day': net_alpha_per_day,
        'net_alpha_annual': net_alpha_annual,
        'est_sharpe': est_sharpe,
    }


def format_horizon(bars):
    """Convert hourly bars to human-readable label."""
    if bars < 24:
        return f"{bars}h"
    elif bars < 168:
        return f"{bars//24}d"
    else:
        return f"{bars//168}w"


def main():
    print("=" * 75)
    print("  IC DECAY CURVE -- HORIZON ANALYSIS")
    print("  Finding where tradable edge lives")
    print("=" * 75)

    # Load data
    data_path = "data/processed/features_data.csv"
    if not os.path.exists(data_path):
        print(f"  ERROR: {data_path} not found")
        sys.exit(1)

    df = pd.read_csv(data_path)
    prices = df['close'].values.astype(np.float64)
    print(f"\n  Data: {len(prices):,} hourly bars")
    print(f"  Price: ${prices[0]:,.2f} -> ${prices[-1]:,.2f} ({(prices[-1]/prices[0]-1)*100:+.1f}%)")
    print(f"  Period: ~{len(prices)/24:.0f} days ({len(prices)/24/30:.1f} months)")

    # Horizons to test
    horizons = [1, 2, 4, 8, 12, 24, 48, 72, 168]

    print(f"\n  Testing {len(horizons)} horizons: {[format_horizon(h) for h in horizons]}")
    print(f"  Cost rate: 0.25% per trade\n")

    results = []
    for h in horizons:
        r = compute_ic_for_horizon(prices, h, cost_rate=0.0025)
        if r is not None:
            results.append(r)
        else:
            print(f"  {format_horizon(h):>4}: insufficient data")

    if not results:
        print("  No valid results. Exiting.")
        sys.exit(1)

    # Print table
    print("-" * 110)
    print(f"{'Horizon':>8} | {'IC(full)':>8} | {'IC(roll)':>8} | {'IC_std':>7} | {'ICIR':>6} | "
          f"{'sigma':>7} | {'alpha/d':>8} | {'cost/d':>7} | {'net/d':>8} | {'net/yr':>8} | {'Sharpe':>7}")
    print("-" * 110)

    best_result = None
    best_net = -9999

    for r in results:
        is_best = ""
        if r['net_alpha_per_day'] > best_net:
            best_net = r['net_alpha_per_day']
            best_result = r
            is_best = " <--"

        print(f"{r['horizon_label']:>8} | "
              f"{r['ic_full']:>+8.4f} | "
              f"{r['ic_rolling_mean']:>+8.4f} | "
              f"{r['ic_rolling_std']:>7.4f} | "
              f"{r['ic_ir']:>+6.2f} | "
              f"{r['sigma_h']*100:>6.2f}% | "
              f"{r['alpha_per_day']*100:>7.4f}% | "
              f"{r['cost_per_day']*100:>6.3f}% | "
              f"{r['net_alpha_per_day']*100:>+7.4f}% | "
              f"{r['net_alpha_annual']*100:>+7.2f}% | "
              f"{r['est_sharpe']:>+7.2f}{is_best}")

    print("-" * 110)

    # Summary
    print(f"\n  OPTIMAL HORIZON: {best_result['horizon_label']}")
    print(f"  IC:              {best_result['ic_rolling_mean']:+.4f} (std={best_result['ic_rolling_std']:.4f})")
    print(f"  Net alpha/day:   {best_result['net_alpha_per_day']*100:+.4f}%")
    print(f"  Net alpha/year:  {best_result['net_alpha_annual']*100:+.2f}%")
    print(f"  Est. Sharpe:     {best_result['est_sharpe']:+.2f}")

    if best_result['net_alpha_per_day'] > 0:
        print(f"\n  POSITIVE EDGE FOUND at {best_result['horizon_label']} horizon.")
        print(f"  Recommendation: Resample to {best_result['horizon_label']} bars and rebuild.")
    else:
        print(f"\n  NO POSITIVE EDGE at any horizon after costs.")
        print(f"  Simple momentum does not work for this asset+period.")
        print(f"  Options:")
        print(f"    1. Try mean-reversion signals instead of momentum")
        print(f"    2. Reduce cost assumption")
        print(f"    3. Longer dataset for more signal")

    # Find breakeven cost
    print(f"\n  --- BREAKEVEN COST ANALYSIS ---")
    for r in results:
        if r['alpha_per_day'] > 0 and r['eff_trades_per_day'] > 0:
            breakeven_cost = r['alpha_per_day'] / (r['eff_trades_per_day'] * 2)
            print(f"  {r['horizon_label']:>4}: breakeven cost = {breakeven_cost*100:.4f}% "
                  f"(current: 0.25%, ratio: {0.0025/breakeven_cost:.1f}x)")

    print("\n" + "=" * 75)


if __name__ == "__main__":
    main()
