# Multi-Exchange ML Trading Bot

A multi-asset quantitative trading system that trains a PPO (Proximal Policy Optimization) reinforcement learning agent in a realistic market environment. Built with transaction costs, slippage modeling, regime detection, and risk management baked into every layer.

## Features

### Realistic Simulation
- **Transaction fees** — 0.06% per trade (maker/taker blend)
- **Slippage modeling** — 0.03% price impact per execution
- **Position constraints** — no infinite leverage, realistic position sizing

### Risk Management
- **Stop-loss** — forced liquidation if unrealized PnL drops below −5%
- **Max drawdown** — episode terminates if drawdown exceeds 30%
- **Regime-adaptive** — risk parameters adjust dynamically based on market regime (bull / bear / sideways)

### Feature Engineering
- **Strictly causal** — all indicators (RSI, MACD, volatility, momentum) are time-shifted to prevent lookahead bias
- **Autoencoder embeddings** — deep-learned state representations for richer signal extraction
- **Multi-timeframe** — features computed across 1h, 4h, and 24h horizons

### Multi-Exchange Data
- Real-time and historical data ingestion from **Coinbase**, **Kraken**, and **Yahoo Finance**
- Unified data pipeline with automatic cleaning and feature computation

### Institutional Reporting
- Sharpe, Sortino, and Calmar ratios
- Equity curve and drawdown analysis
- Detailed trade logs with per-trade attribution

## Getting Started

### Prerequisites
- Python 3.10+
- pip

### Installation

```bash
git clone https://github.com/Kanihsahiwninf/multi-exchange-trading-bot.git
cd multi-exchange-trading-bot
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # macOS / Linux
pip install -r requirements.txt
```

### Prepare Data

Fetch historical market data from an exchange:

```bash
# Coinbase
python run_pipeline.py --source coinbase --symbol BTC-USD --interval 1h \
    --start "2024-01-01" --end "2024-06-01"

# Kraken
python run_pipeline.py --source kraken --symbol XBTUSD --interval 1h \
    --start "2024-01-01" --end "2024-06-01"
```

### Train the RL Agent

Train the PPO agent on the first 70% of your dataset:

```bash
python main.py --data data/processed/features_data.csv --epochs 20 --mode train
```

### Backtest

Evaluate the trained agent on the remaining 30% (out-of-sample):

```bash
python main.py --data data/processed/features_data.csv --mode backtest
```

### Paper Trading

Run the live trading orchestrator in paper mode:

```bash
python live_trader.py --assets BTC-USD,ETH-USD,SOL-USD --mode paper --interval 3600
```

## Project Structure

```
├── main.py                  # Pipeline orchestrator (train / backtest)
├── rl_agent.py              # Gym trading environment & PPO agent
├── multi_asset_env.py       # Multi-asset Gym environment
├── multi_asset_ppo.py       # Multi-asset PPO with shared encoders
├── feature_engineer.py      # Causal feature generation (RSI, MACD, autoencoder)
├── feature_preprocessor.py  # Feature scaling and preprocessing
├── backtester.py            # Performance reporting and plotting
├── momentum_baseline.py     # Deterministic momentum baseline strategy
├── signal_diagnostics.py    # Feature IC analysis and signal gating
├── mathematical_audit.py    # Environment math verification (8-step audit)
├── horizon_analysis.py      # Multi-horizon return analysis
│
├── coinbase_streamer.py     # Coinbase data ingestion
├── kraken_streamer.py       # Kraken data ingestion
├── yfinance_streamer.py     # Yahoo Finance data ingestion
├── csv_ingestor.py          # CSV data loader and cleaner
├── data_ingestor.py         # Unified data ingestion interface
├── data_processor.py        # Data loading and preprocessing
├── run_pipeline.py          # CLI for fetch → clean → feature pipeline
├── resample_data.py         # OHLCV resampling utilities
│
├── asset_config.py          # Asset registry and cost configuration
├── asset_ranker.py          # Cross-asset ranking and screening
├── universe_scanner.py      # Market universe scanning
├── screen.py                # Portfolio screening CLI
│
├── portfolio_optimizer.py   # Mean-variance and risk-parity optimization
├── covariance.py            # Covariance estimation (shrinkage, EWM, DCC)
├── risk_manager.py          # Portfolio risk checks and constraints
├── rebalancer.py            # Rebalance trigger logic and execution
├── execution_simulator.py   # Trade execution with slippage simulation
├── regime_model.py          # HMM-based market regime detection
│
├── live_trader.py           # Live / paper trading orchestrator
├── dashboard.py             # Real-time portfolio dashboard
│
├── tests/
│   ├── test_data_ingestor.py
│   └── test_environment.py
│
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Mathematical Verification

The environment includes an 8-step mathematical audit (`mathematical_audit.py`) that verifies:

1. **Invariant tests** — flat position keeps value constant, long matches buy-and-hold, short matches inverse
2. **Return distribution** — sanity checks on price data
3. **Cost magnitude** — ensures trading costs don't dominate returns
4. **Reward normalization** — verifies reward scale is appropriate for PPO
5. **Survival constraints** — portfolio never reaches zero
6. **Action distribution** — confirms meaningful signal, not noise

Run it before training:

```bash
python mathematical_audit.py
```

## License

MIT — see [LICENSE](LICENSE) for details.
