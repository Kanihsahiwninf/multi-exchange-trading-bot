# Professional ML Trading Simulator

A high-fidelity quantitative trading simulator that trains a PPO Reinforcement Learning agent in a realistic market environment. Features **transaction costs**, **slippage**, **risk management**, and advanced **regime detection**.

## Key Features

- **Realistic Simulation**:
  - **Fees**: 0.06% per trade (Maker/Taker blend).
  - **Slippage**: 0.03% price impact.
  - **Constraints**: No infinite buys. Position targeting logic.
- **Risk Management**:
  - **Stop Loss**: Forced liquidation if unrealized PnL < -5%.
  - **Max Drawdown**: Episode terminates if drawdown > 30%.
  - **Regime-Adaptive**: Adjusts risk based on Market Regime (Bull/Bear/Sideways).
- **Advanced Feature Engineering**:
  - **No Lookahead**: All indicators (RSI, MACD, Volatility) are strictly causal (shifted).
  - **Deep Learning**: Autoencoder embeddings for state representation.
- **Professional Metrics**:
  - Sharpe Ratio, Sortino Ratio, Calmar Ratio.
  - Equity Curve & Drawdown Analysis.
  - Detailed Trade Logs (`trade_log.csv`).

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Train the Agent (Professional Mode)

Trains the agent on the **first 70%** of the data (Train Set).

```bash
python main.py --data test_sample.csv --epochs 20 --mode train
```

### 2. Backtest (Out-of-Sample)

Tests the agent on the **last 30%** of the data (Test Set).

```bash
python main.py --data test_sample.csv --mode backtest
```

### 3. Fetch Market Data

Ingest real market data from Coinbase or Kraken:

```bash
# Coinbase Historical
python run_pipeline.py --source coinbase --symbol BTC-USD --interval 1h --start "2024-01-01" --end "2024-02-01"

# Kraken Historical
python run_pipeline.py --source kraken --symbol XBTUSD --interval 1h --start "2026-01-01" --end "2026-02-01"
```

## Project Structure

- `rl_agent.py`: **Pro Trading Environment** (Gym) & PPO Agent.
- `backtester.py`: **Institutional Reporting** & Plots.
- `feature_engineer.py`: **Causal Features** (RSI, MACD, Autoencoder).
- `main.py`: **Pipeline Orchestrator** (Train/Test Split).
- `coinbase_streamer.py` / `kraken_streamer.py`: Live Data Connectors.
