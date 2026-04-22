"""
asset_config.py -- Central Asset Registry & Cost Models
========================================================
Every tradable instrument is defined here.
Supports crypto (Coinbase, Kraken) and stocks/ETFs (yfinance).

Cost models are per asset type (crypto has higher fees, stocks near-zero).
"""

from typing import Dict, List, Optional
from dataclasses import dataclass, field


@dataclass
class AssetSpec:
    """Specification for a single tradable asset."""
    symbol: str            # Exchange-native symbol (e.g. "BTC-USD", "AAPL")
    display_name: str      # Human-readable name
    source: str            # Data source: "coinbase", "kraken", "yfinance"
    asset_type: str        # "crypto", "stock", "etf"
    sector: str = "general"  # For sector limit enforcement
    min_volume: float = 0  # Minimum daily volume to consider tradable
    # Cost overrides (if None, uses type default)
    tc_rate: Optional[float] = None
    slippage: Optional[float] = None


# ─────────────────────────────────────────────────────────
#  ASSET REGISTRY
# ─────────────────────────────────────────────────────────

ASSET_REGISTRY: Dict[str, AssetSpec] = {
    # ── CRYPTO — Coinbase ──────────────────────────────
    "BTC-USD": AssetSpec(
        symbol="BTC-USD", display_name="Bitcoin",
        source="coinbase", asset_type="crypto", sector="crypto_l1",
        min_volume=100,
    ),
    "ETH-USD": AssetSpec(
        symbol="ETH-USD", display_name="Ethereum",
        source="coinbase", asset_type="crypto", sector="crypto_l1",
        min_volume=500,
    ),
    "SOL-USD": AssetSpec(
        symbol="SOL-USD", display_name="Solana",
        source="coinbase", asset_type="crypto", sector="crypto_l1",
        min_volume=1000,
    ),
    "AVAX-USD": AssetSpec(
        symbol="AVAX-USD", display_name="Avalanche",
        source="coinbase", asset_type="crypto", sector="crypto_l1",
        min_volume=500,
    ),
    "LINK-USD": AssetSpec(
        symbol="LINK-USD", display_name="Chainlink",
        source="coinbase", asset_type="crypto", sector="crypto_defi",
        min_volume=500,
    ),
    "AAVE-USD": AssetSpec(
        symbol="AAVE-USD", display_name="Aave",
        source="coinbase", asset_type="crypto", sector="crypto_defi",
        min_volume=200,
    ),
    "UNI-USD": AssetSpec(
        symbol="UNI-USD", display_name="Uniswap",
        source="coinbase", asset_type="crypto", sector="crypto_defi",
        min_volume=300,
    ),
    "DOGE-USD": AssetSpec(
        symbol="DOGE-USD", display_name="Dogecoin",
        source="coinbase", asset_type="crypto", sector="crypto_meme",
        min_volume=5000,
    ),

    # ── CRYPTO — Kraken ────────────────────────────────
    "XBT/USD": AssetSpec(
        symbol="XBTUSD", display_name="Bitcoin (Kraken)",
        source="kraken", asset_type="crypto", sector="crypto_l1",
        min_volume=100,
    ),
    "ETH/USD": AssetSpec(
        symbol="ETHUSD", display_name="Ethereum (Kraken)",
        source="kraken", asset_type="crypto", sector="crypto_l1",
        min_volume=500,
    ),

    # ── US STOCKS — yfinance ───────────────────────────
    "AAPL": AssetSpec(
        symbol="AAPL", display_name="Apple",
        source="yfinance", asset_type="stock", sector="tech",
        min_volume=1e6,
    ),
    "MSFT": AssetSpec(
        symbol="MSFT", display_name="Microsoft",
        source="yfinance", asset_type="stock", sector="tech",
        min_volume=1e6,
    ),
    "NVDA": AssetSpec(
        symbol="NVDA", display_name="NVIDIA",
        source="yfinance", asset_type="stock", sector="tech",
        min_volume=1e6,
    ),
    "GOOGL": AssetSpec(
        symbol="GOOGL", display_name="Alphabet",
        source="yfinance", asset_type="stock", sector="tech",
        min_volume=1e6,
    ),
    "AMZN": AssetSpec(
        symbol="AMZN", display_name="Amazon",
        source="yfinance", asset_type="stock", sector="tech",
        min_volume=1e6,
    ),
    "TSLA": AssetSpec(
        symbol="TSLA", display_name="Tesla",
        source="yfinance", asset_type="stock", sector="auto",
        min_volume=1e6,
    ),
    "META": AssetSpec(
        symbol="META", display_name="Meta Platforms",
        source="yfinance", asset_type="stock", sector="tech",
        min_volume=1e6,
    ),
    "JPM": AssetSpec(
        symbol="JPM", display_name="JPMorgan Chase",
        source="yfinance", asset_type="stock", sector="finance",
        min_volume=5e5,
    ),
    "V": AssetSpec(
        symbol="V", display_name="Visa",
        source="yfinance", asset_type="stock", sector="finance",
        min_volume=5e5,
    ),
    "UNH": AssetSpec(
        symbol="UNH", display_name="UnitedHealth",
        source="yfinance", asset_type="stock", sector="healthcare",
        min_volume=3e5,
    ),

    # ── ETFs — yfinance ────────────────────────────────
    "SPY": AssetSpec(
        symbol="SPY", display_name="S&P 500 ETF",
        source="yfinance", asset_type="etf", sector="broad_market",
        min_volume=5e6,
    ),
    "QQQ": AssetSpec(
        symbol="QQQ", display_name="NASDAQ 100 ETF",
        source="yfinance", asset_type="etf", sector="tech",
        min_volume=5e6,
    ),
    "IWM": AssetSpec(
        symbol="IWM", display_name="Russell 2000 ETF",
        source="yfinance", asset_type="etf", sector="small_cap",
        min_volume=2e6,
    ),
    "GLD": AssetSpec(
        symbol="GLD", display_name="Gold ETF",
        source="yfinance", asset_type="etf", sector="commodities",
        min_volume=1e6,
    ),
    "TLT": AssetSpec(
        symbol="TLT", display_name="20+ Year Treasury Bond ETF",
        source="yfinance", asset_type="etf", sector="bonds",
        min_volume=1e6,
    ),
    "XLE": AssetSpec(
        symbol="XLE", display_name="Energy Select Sector ETF",
        source="yfinance", asset_type="etf", sector="energy",
        min_volume=1e6,
    ),
    "XLF": AssetSpec(
        symbol="XLF", display_name="Financial Select Sector ETF",
        source="yfinance", asset_type="etf", sector="finance",
        min_volume=2e6,
    ),
}


# ─────────────────────────────────────────────────────────
#  COST MODELS
# ─────────────────────────────────────────────────────────

COST_MODELS: Dict[str, Dict[str, float]] = {
    "crypto": {
        "tc_rate": 0.0020,    # 0.20% transaction cost
        "slippage": 0.0005,   # 0.05% slippage
        "total": 0.0025,      # 0.25% total
    },
    "stock": {
        "tc_rate": 0.0000,    # Commission-free (Robinhood era)
        "slippage": 0.0001,   # ~1bps
        "total": 0.0001,
    },
    "etf": {
        "tc_rate": 0.0000,
        "slippage": 0.0001,
        "total": 0.0001,
    },
}


def get_cost_rate(asset_key: str) -> float:
    """Get the total transaction cost rate for an asset."""
    if asset_key not in ASSET_REGISTRY:
        return 0.0025  # default to crypto
    spec = ASSET_REGISTRY[asset_key]
    if spec.tc_rate is not None and spec.slippage is not None:
        return spec.tc_rate + spec.slippage
    return COST_MODELS.get(spec.asset_type, COST_MODELS["crypto"])["total"]


def get_assets_by_source(source: str) -> List[str]:
    """Get all asset keys for a given source."""
    return [k for k, v in ASSET_REGISTRY.items() if v.source == source]


def get_assets_by_type(asset_type: str) -> List[str]:
    """Get all asset keys for a given type."""
    return [k for k, v in ASSET_REGISTRY.items() if v.asset_type == asset_type]


def get_assets_by_sector(sector: str) -> List[str]:
    """Get all asset keys for a given sector."""
    return [k for k, v in ASSET_REGISTRY.items() if v.sector == sector]


def get_universe(universe: str = "all") -> List[str]:
    """Get a predefined universe of assets.

    Universes:
        'crypto'  - All crypto assets
        'stocks'  - All individual stocks
        'etfs'    - All ETFs
        'all'     - Everything
        'sp500_sample' - Sample of S&P 500 stocks + major ETFs
        'crypto_majors' - BTC, ETH, SOL only
    """
    if universe == "crypto":
        return get_assets_by_type("crypto")
    elif universe == "stocks":
        return get_assets_by_type("stock")
    elif universe == "etfs":
        return get_assets_by_type("etf")
    elif universe == "all":
        return list(ASSET_REGISTRY.keys())
    elif universe == "sp500_sample":
        return get_assets_by_type("stock") + get_assets_by_type("etf")
    elif universe == "crypto_majors":
        return ["BTC-USD", "ETH-USD", "SOL-USD"]
    else:
        return list(ASSET_REGISTRY.keys())
