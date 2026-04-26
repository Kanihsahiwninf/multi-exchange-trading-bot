"""
run_pipeline.py — CLI Entry Point for the Data Ingestion Pipeline
==================================================================

Usage
-----
CSV mode:
    python run_pipeline.py --source csv --file path/to/data.csv

Coinbase mode (historical download):
    python run_pipeline.py --source coinbase --symbol BTC-USD --interval 1h \\
                           --start "2024-01-01" --end "2024-02-01"

Kraken mode (historical download):
    python run_pipeline.py --source kraken --symbol XBTUSD --interval 1h \\
                           --start "2024-01-01" --end "2024-02-01"

Live stream mode (Coinbase or Kraken):
    python run_pipeline.py --source coinbase --symbol BTC-USD --interval 1m --live
    python run_pipeline.py --source kraken --symbol XBTUSD --interval 1m --live
"""

import os
import sys
import json
import time
import argparse
import logging

import pandas as pd

from data_ingestor import DataIngestor
from feature_preprocessor import FeaturePreprocessor

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "data", "processed")


def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def run_csv(args):
    """Ingest CSV → clean → preprocess → save."""
    ingestor = DataIngestor(
        source="csv",
        filepath=args.file,
        mad_threshold=args.mad_threshold,
    )
    df = ingestor.get_clean_dataframe()
    return df, ingestor.data_report


def run_exchange_historical(args):
    """Fetch historical candles from Coinbase/Kraken → clean → preprocess → save."""
    ingestor = DataIngestor(
        source=args.source,
        symbol=args.symbol,
        interval=args.interval,
        start=args.start,
        end=args.end,
    )
    df = ingestor.get_clean_dataframe()
    return df, ingestor.data_report


def run_exchange_live(args):
    """Stream live candles via WebSocket (Coinbase or Kraken)."""
    if args.source == "coinbase":
        from coinbase_streamer import CoinbaseDataStreamer
        streamer = CoinbaseDataStreamer()
    elif args.source == "kraken":
        from kraken_streamer import KrakenDataStreamer
        streamer = KrakenDataStreamer()
    else:
        logger.error("Live streaming not supported for source '%s'", args.source)
        sys.exit(1)

    def on_candle(buffer_df: pd.DataFrame):
        logger.info("Buffer size: %d | Latest close: %.2f",
                     len(buffer_df), buffer_df["close"].iloc[-1])
        # Here you could feed buffer_df into the model pipeline
        # model_signal = model.predict(buffer_df)

    logger.info("Starting live stream for %s %s via %s …", args.symbol, args.interval, args.source)
    logger.info("Press Ctrl+C to stop.")
    streamer.stream_live_klines(args.symbol, args.interval, callback=on_candle)

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        streamer.stop_stream()
        logger.info("Stopped.")
        # Save whatever is in the buffer
        if not streamer.live_buffer.empty:
            ensure_output_dir()
            path = os.path.join(OUTPUT_DIR, "live_buffer.csv")
            streamer.live_buffer.to_csv(path, index=False)
            logger.info("Saved live buffer to %s", path)
    sys.exit(0)


def main():
    parser = argparse.ArgumentParser(description="ML Trading Bot — Data Ingestion Pipeline")
    parser.add_argument("--source", type=str, required=True, choices=["csv", "coinbase", "kraken", "yfinance"],
                        help="Data source: csv, coinbase, or kraken")
    parser.add_argument("--file", type=str, default=None,
                        help="Path to CSV file (required if source=csv)")
    parser.add_argument("--symbol", type=str, default="BTC-USD",
                        help="Trading pair symbol (e.g. BTC-USD for Coinbase, XBTUSD for Kraken)")
    parser.add_argument("--interval", type=str, default="1h",
                        help="Candle interval: 1m, 5m, 15m, 1h, 1d, etc.")
    parser.add_argument("--start", type=str, default="2024-01-01",
                        help="Start date for historical download")
    parser.add_argument("--end", type=str, default=None,
                        help="End date for historical download")
    parser.add_argument("--live", action="store_true",
                        help="Enable live WebSocket streaming mode")
    parser.add_argument("--mad-threshold", type=float, default=12.0, dest="mad_threshold",
                        help="MAD outlier threshold (CSV cleaning)")
    args = parser.parse_args()

    # ── Live mode shortcut ────────────────────────────────
    if args.live:
        run_exchange_live(args)
        return

    # ── Historical / CSV mode ─────────────────────────────
    if args.source == "csv":
        if not args.file:
            parser.error("--file is required when --source=csv")
        df, report = run_csv(args)
    else:
        df, report = run_exchange_historical(args)

    if df.empty:
        print("\n⚠  No data returned for the requested range.")
        print("   Try a more recent date range, or check that the symbol is valid.")
        print(f"   Source: {args.source} | Symbol: {args.symbol} | {args.start} → {args.end}")
        sys.exit(0)

    # ── Feature preprocessing ─────────────────────────────
    logger.info("Computing quant features …")
    preprocessor = FeaturePreprocessor(df)
    features_df = preprocessor.compute_all()

    # ── Save outputs ──────────────────────────────────────
    ensure_output_dir()

    cleaned_path = os.path.join(OUTPUT_DIR, "cleaned_data.csv")
    features_path = os.path.join(OUTPUT_DIR, "features_data.csv")
    report_path = os.path.join(OUTPUT_DIR, "data_report.json")

    df.to_csv(cleaned_path, index=False)
    features_df.to_csv(features_path, index=False)

    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    # ── Print summary ─────────────────────────────────────
    print("\n" + "=" * 60)
    print("  DATA INGESTION PIPELINE — COMPLETE")
    print("=" * 60)
    print(f"  Source           : {report.get('source', 'N/A')}")
    print(f"  Rows (initial)   : {report.get('initial_rows', 'N/A')}")
    print(f"  Rows (final)     : {report.get('final_rows', 'N/A')}")
    print(f"  Removed          : {report.get('rows_removed_pct', 0):.1f}%")
    print(f"  Timeframe        : {report.get('detected_timeframe', report.get('interval', 'N/A'))}")
    print(f"  Coverage         : {report.get('timestamp_start')} → {report.get('timestamp_end')}")
    print(f"  Features computed: {len(preprocessor.get_feature_columns())}")
    print("-" * 60)
    print(f"  Cleaned CSV  : {cleaned_path}")
    print(f"  Features CSV : {features_path}")
    print(f"  Report JSON  : {report_path}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
