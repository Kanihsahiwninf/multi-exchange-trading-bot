"""
fetch_data.py — Bootstrap data for the PPO Trading System
==========================================================
Downloads OHLCV data via yfinance and saves it as a CSV ready
for main.py consumption.

Usage:
    python fetch_data.py                          # BTC-USD 1h, 2 years
    python fetch_data.py --symbol AAPL --interval 1d --start 2022-01-01
    python fetch_data.py --symbol ETH-USD --interval 1h --output eth_data.csv
"""

import argparse
import os
import sys
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def fetch_and_save(symbol: str, interval: str, start: str, end: str = None, output: str = None) -> str:
    """Fetch data via yfinance and save to CSV. Returns the output path."""
    from yfinance_streamer import YFinanceStreamer

    streamer = YFinanceStreamer()
    print(f"\n  Fetching {symbol} ({interval}) from {start} → {end or 'now'} ...")
    df = streamer.fetch_klines(symbol=symbol, interval=interval, start=start, end=end)

    if df.empty:
        print(f"  ERROR: No data returned for {symbol}. Check symbol and date range.")
        sys.exit(1)

    # Determine output path
    if output is None:
        output = "features_data.csv"

    # Also save to data/processed/ for run_pipeline compatibility
    os.makedirs(os.path.join("data", "processed"), exist_ok=True)
    processed_path = os.path.join("data", "processed", os.path.basename(output))

    df.to_csv(output, index=False)
    df.to_csv(processed_path, index=False)

    print(f"\n{'='*60}")
    print(f"  DATA DOWNLOAD COMPLETE")
    print(f"{'='*60}")
    print(f"  Symbol    : {symbol}")
    print(f"  Interval  : {interval}")
    print(f"  Rows      : {len(df):,}")
    print(f"  Coverage  : {df['timestamp'].iloc[0]} → {df['timestamp'].iloc[-1]}")
    print(f"  Saved to  : {output}")
    print(f"  Also at   : {processed_path}")
    print(f"{'='*60}")
    print(f"\n  Next step: python main.py --data {output} --epochs 50 --mode full\n")

    return output


def main():
    parser = argparse.ArgumentParser(description="Fetch OHLCV data for the trading system")
    parser.add_argument("--symbol", type=str, default="BTC-USD",
                        help="Ticker symbol (default: BTC-USD)")
    parser.add_argument("--interval", type=str, default="1h",
                        choices=["1m", "2m", "5m", "15m", "30m", "1h", "1d", "1w", "1mo"],
                        help="Candle interval (default: 1h)")
    parser.add_argument("--start", type=str, default="2025-01-01",
                        help="Start date (default: 2025-01-01)")
    parser.add_argument("--end", type=str, default=None,
                        help="End date (default: today)")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Output CSV filename (default: features_data.csv)")
    args = parser.parse_args()

    fetch_and_save(
        symbol=args.symbol,
        interval=args.interval,
        start=args.start,
        end=args.end,
        output=args.output,
    )


if __name__ == "__main__":
    main()
