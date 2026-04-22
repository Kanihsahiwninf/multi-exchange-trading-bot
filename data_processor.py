import pandas as pd
import numpy as np
from typing import Optional


class DataProcessor:
    """
    Handles data loading and basic preprocessing for the trading bot.
    """
    def __init__(self):
        self.data: Optional[pd.DataFrame] = None

    def load_data(self, filepath: str) -> pd.DataFrame:
        """
        Loads CSV data from a file.
        Expected columns: 'timestamp', 'open', 'high', 'low', 'close', 'volume'.
        Optional columns for OFI: 'bid_size', 'ask_size'.
        """
        try:
            df = pd.read_csv(filepath)
            # Ensure timestamp is datetime and set as index
            if 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                df.set_index('timestamp', inplace=True)

            # Sort by time just in case
            df.sort_index(inplace=True)
            self.data = df
            print(f"Loaded {len(df)} rows from {filepath}.")
            return self.data
        except Exception as e:
            print(f"Error loading data: {e}")
            raise

    def compute_basic_features(self) -> pd.DataFrame:
        """
        Computes basic financial metrics:
        - Log Returns
        - Realized Volatility (rolling std dev of returns)
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")

        # Log Returns: ln(P_t / P_{t-1})
        self.data['log_ret'] = np.log(self.data['close'] / self.data['close'].shift(1))
        self.data['log_ret'] = self.data['log_ret'].fillna(0)

        return self.data

    def compute_vwap(self, window: int = 24) -> pd.DataFrame:
        """
        Computes Volume Weighted Average Price (VWAP) over a rolling window.
        VWAP = Sum(Price * Volume) / Sum(Volume)
        """
        if self.data is None:
            raise ValueError("Data not loaded.")

        # Typical Price
        tp = (self.data['high'] + self.data['low'] + self.data['close']) / 3

        # Rolling VWAP
        tp_vol = tp * self.data['volume']
        vol_sum = self.data['volume'].rolling(window=window).sum()
        self.data['vwap'] = tp_vol.rolling(window=window).sum() / (vol_sum + 1e-10)

        return self.data

    def compute_ofi(self) -> pd.DataFrame:
        """
        Computes Order Flow Imbalance (OFI).
        OFI = (bid_size - ask_size) / (bid_size + ask_size)
        Requires 'bid_size' and 'ask_size' columns.
        """
        if self.data is None:
            raise ValueError("Data not loaded.")

        if 'bid_size' not in self.data.columns or 'ask_size' not in self.data.columns:
            print("Warning: 'bid_size' or 'ask_size' columns missing. Skipping OFI computation.")
            return self.data

        epsilon = 1e-8
        bid_size = self.data['bid_size']
        ask_size = self.data['ask_size']
        self.data['ofi'] = (bid_size - ask_size) / (bid_size + ask_size + epsilon)

        return self.data

    def get_processed_data(self) -> pd.DataFrame:
        """Returns the current state of the DataFrame."""
        if self.data is None:
            raise ValueError("Data not loaded.")
        return self.data
