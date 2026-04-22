"""
resample_data.py -- Aggregate Hourly OHLCV to Lower Frequencies
================================================================
Resamples 1H data to 4H, 8H, or daily bars.

OHLCV aggregation rules:
    open  = first
    high  = max
    low   = min
    close = last
    volume = sum
"""

import sys
import io
import os
import argparse

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd


def resample_ohlcv(df, target_bars):
    """
    Resample OHLCV data from 1H to target_bars hours.

    Parameters:
        df: DataFrame with columns [timestamp, open, high, low, close, volume]
        target_bars: number of 1H bars per output bar (e.g., 4 for 4H)

    Returns:
        Resampled DataFrame
    """
    # Ensure we have a timestamp column
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.set_index('timestamp')
    elif not isinstance(df.index, pd.DatetimeIndex):
        # Try to parse the index
        df.index = pd.to_datetime(df.index)

    df = df.sort_index()

    # Determine resample frequency
    freq_map = {
        1: '1h', 2: '2h', 4: '4h', 8: '8h',
        12: '12h', 24: '1D', 48: '2D', 168: '7D',
    }
    freq = freq_map.get(target_bars, f'{target_bars}h')

    # OHLCV aggregation
    agg_rules = {
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum',
    }

    # Only aggregate columns that exist
    available_rules = {k: v for k, v in agg_rules.items() if k in df.columns}

    resampled = df.resample(freq).agg(available_rules)
    resampled = resampled.dropna(subset=['close'])  # Drop empty bars

    # Reset index to have timestamp as column
    resampled = resampled.reset_index()
    resampled = resampled.rename(columns={'index': 'timestamp'})
    if 'timestamp' not in resampled.columns and resampled.index.name == 'timestamp':
        resampled = resampled.reset_index()

    return resampled


def main():
    parser = argparse.ArgumentParser(description='Resample OHLCV data')
    parser.add_argument('--input', default='data/processed/features_data.csv',
                        help='Input CSV path (1H data)')
    parser.add_argument('--hours', type=int, default=4,
                        help='Target bar size in hours (default: 4)')
    parser.add_argument('--output', default=None,
                        help='Output CSV path (auto-generated if not specified)')
    args = parser.parse_args()

    if args.output is None:
        base = os.path.splitext(args.input)[0]
        args.output = f"{base}_{args.hours}h.csv"

    print("=" * 60)
    print(f"  RESAMPLE: {args.hours}H bars")
    print("=" * 60)

    # Load
    print(f"\n  Input:  {args.input}")
    df = pd.read_csv(args.input)
    print(f"  Rows:   {len(df):,}")

    # Resample
    resampled = resample_ohlcv(df, args.hours)
    print(f"  Output: {len(resampled):,} bars ({args.hours}H)")

    # Sanity checks
    prices_orig = df['close'].values
    prices_new = resampled['close'].values
    print(f"\n  Price check:")
    print(f"    Original first/last: ${prices_orig[0]:,.2f} / ${prices_orig[-1]:,.2f}")
    print(f"    Resampled first/last: ${prices_new[0]:,.2f} / ${prices_new[-1]:,.2f}")

    orig_ret = prices_orig[-1] / prices_orig[0] - 1
    new_ret = prices_new[-1] / prices_new[0] - 1
    print(f"    Original total return:  {orig_ret*100:+.2f}%")
    print(f"    Resampled total return: {new_ret*100:+.2f}%")

    diff = abs(orig_ret - new_ret) / (abs(orig_ret) + 1e-8) * 100
    if diff > 1.0:
        print(f"    WARNING: Returns differ by {diff:.1f}%!")
    else:
        print(f"    Returns match within {diff:.2f}% -- OK")

    # Vol comparison
    orig_vol = np.std(np.diff(prices_orig) / prices_orig[:-1]) * np.sqrt(24 * 365) * 100
    new_vol = np.std(np.diff(prices_new) / prices_new[:-1]) * np.sqrt(24 / args.hours * 365) * 100
    print(f"    Annualized vol (orig):  {orig_vol:.1f}%")
    print(f"    Annualized vol (resamp): {new_vol:.1f}%")

    # Save
    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else '.', exist_ok=True)
    resampled.to_csv(args.output, index=False)
    print(f"\n  Saved: {args.output}")
    print("=" * 60)


if __name__ == "__main__":
    main()
