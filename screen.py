"""
screen.py -- Universe Screening CLI
=====================================
Scans exchanges, ranks assets, and selects a diversified portfolio.

Usage:
    python screen.py --universe crypto --top 10
    python screen.py --universe sp500 --top 20
    python screen.py --universe all --top 15 --save portfolio.json
    python screen.py --universe etfs
"""

import argparse
import json
import os
import sys
import logging

import pandas as pd

from universe_scanner import UniverseScanner
from asset_ranker import AssetRanker

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main():
    parser = argparse.ArgumentParser(description="ML Trading Bot — Universe Screening")
    parser.add_argument("--universe", type=str, default="crypto",
                        choices=["crypto", "stocks", "sp500", "etfs", "all"],
                        help="Which universe to scan")
    parser.add_argument("--top", type=int, default=10,
                        help="Number of top assets to select")
    parser.add_argument("--save", type=str, default=None,
                        help="Save portfolio to JSON file")
    parser.add_argument("--source", type=str, default="coinbase",
                        choices=["coinbase", "kraken", "all"],
                        help="Crypto exchange source")
    parser.add_argument("--interval", type=str, default="1d",
                        help="Data interval for ranking features")
    parser.add_argument("--lookback", type=str, default="2024-01-01",
                        help="Start date for historical data")
    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("  ML TRADING BOT — UNIVERSE SCREENING")
    print("=" * 70)
    print(f"  Universe: {args.universe}")
    print(f"  Top-N:    {args.top}")

    scanner = UniverseScanner()
    ranker = AssetRanker()

    # ── Step 1: Scan available assets ─────────────────
    print(f"\n  Scanning {args.universe} universe...")

    if args.universe == "crypto":
        scanned = scanner.scan_crypto(args.source)
    elif args.universe in ("stocks", "sp500"):
        scanned = scanner.scan_stocks(universe="sp500")
    elif args.universe == "etfs":
        scanned = scanner.scan_etfs()
    elif args.universe == "all":
        scanned = scanner.scan_all(crypto_source=args.source)
    else:
        scanned = pd.DataFrame()

    if scanned.empty:
        print("  No assets found. Check your network connection.")
        sys.exit(1)

    print(f"  Found {len(scanned)} assets.")

    # ── Step 2: Fetch historical data for ranking ─────
    print(f"\n  Fetching historical data for ranking...")

    symbols = scanned["symbol"].tolist()[:50]  # Cap at 50 for speed

    # Use appropriate streamer
    ohlcv_dict = {}
    from yfinance_streamer import YFinanceStreamer

    # Group by source
    for source in scanned["source"].unique():
        source_symbols = scanned[scanned["source"] == source]["symbol"].tolist()[:30]

        if source == "yfinance":
            streamer = YFinanceStreamer()
            data = streamer.fetch_multiple(source_symbols, args.interval, args.lookback)
            ohlcv_dict.update(data)
        elif source == "coinbase":
            from coinbase_streamer import CoinbaseDataStreamer
            streamer = CoinbaseDataStreamer()
            for sym in source_symbols[:15]:  # Limit for speed
                try:
                    df = streamer.fetch_klines(sym, "1h", args.lookback)
                    if not df.empty and len(df) > 50:
                        ohlcv_dict[sym] = df
                except Exception as e:
                    logger.debug("Skip %s: %s", sym, e)
        elif source == "kraken":
            from kraken_streamer import KrakenDataStreamer
            streamer = KrakenDataStreamer()
            for sym in source_symbols[:10]:
                try:
                    df = streamer.fetch_klines(sym, "1h", args.lookback)
                    if not df.empty and len(df) > 50:
                        ohlcv_dict[sym] = df
                except Exception as e:
                    logger.debug("Skip %s: %s", sym, e)

    if not ohlcv_dict:
        print("  Could not fetch data for any assets.")
        sys.exit(1)

    print(f"  Got data for {len(ohlcv_dict)} assets.")

    # ── Step 3: Compute ranking features ──────────────
    print(f"\n  Computing ranking features...")
    features_df = ranker.compute_ranking_features(ohlcv_dict)

    if features_df.empty:
        print("  No features computed.")
        sys.exit(1)

    # ── Step 4: Rank and select ───────────────────────
    top_symbols = ranker.rank(features_df, top_n=args.top)
    ranker.print_rankings(features_df, top_n=args.top)

    print(f"\n  SELECTED PORTFOLIO ({len(top_symbols)} assets):")
    for i, sym in enumerate(top_symbols):
        print(f"    {i+1}. {sym}")

    # ── Step 5: Save if requested ─────────────────────
    if args.save:
        portfolio = {
            "assets": top_symbols,
            "universe": args.universe,
            "source": args.source,
            "interval": args.interval,
            "lookback": args.lookback,
            "features": features_df[features_df["symbol"].isin(top_symbols)].to_dict(orient="records"),
        }
        with open(args.save, "w") as f:
            json.dump(portfolio, f, indent=2, default=str)
        print(f"\n  Portfolio saved to: {args.save}")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
