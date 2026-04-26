"""
run_everything.py -- End-to-End Multi-Asset Pipeline
======================================================
This script orchestrates the entire multi-asset machine learning pipeline:
1. Parses an asset list (from a portfolio JSON or comma-separated list).
2. Fetches historical data for all assets via yfinance.
3. Computes engineered features for all assets.
4. Aligns and splits the data into train/test sets.
5. Trains the MultiAssetPPOAgent using the MultiAssetTradingEnv.
6. Evaluates the agent out-of-sample and reports performance metrics.

Usage:
    python run_everything.py --portfolio portfolio.json --mode full
    python run_everything.py --assets BTC-USD,ETH-USD,SOL-USD --epochs 10 --mode full
"""

import argparse
import json
import os
import sys

import pandas as pd
import numpy as np
import torch

from yfinance_streamer import YFinanceStreamer
from feature_engineer import FeatureEngineer
from multi_asset_env import MultiAssetTradingEnv
from multi_asset_ppo import MultiAssetPPOAgent, MultiAssetRolloutBuffer

def get_assets(args):
    """Determine the list of assets to trade."""
    assets = []
    if args.portfolio and os.path.exists(args.portfolio):
        with open(args.portfolio, 'r') as f:
            data = json.load(f)
            if isinstance(data, dict) and 'assets' in data:
                assets = data['assets']
            elif isinstance(data, list):
                assets = data
    elif args.assets:
        assets = [x.strip() for x in args.assets.split(',')]
    else:
        assets = ['AAPL', 'MSFT', 'NVDA'] # default
    return assets

def fetch_and_engineer(assets, start_date="2023-01-01"):
    """Fetch OHLCV data and engineer features for a list of assets."""
    data_dict = {}
    streamer = YFinanceStreamer()
    
    print("\n" + "="*60)
    print("  PHASE 1: DATA FETCHING & FEATURE ENGINEERING")
    print("="*60)
    
    for symbol in assets:
        print(f"  Fetching data for {symbol}...")
        try:
            df = streamer.fetch_klines(symbol, interval='1d', start=start_date)
            if df.empty or len(df) < 100:
                print(f"  [WARN] Insufficient data for {symbol}. Skipping.")
                continue
                
            # Ensure log_ret exists for FeatureEngineer
            if 'log_ret' not in df.columns:
                df['log_ret'] = np.log(df['close'] / df['close'].shift(1)).fillna(0)
                
            fe = FeatureEngineer(df)
            full_df = fe.compute_all().fillna(0)
            
            # Remove warmup bars
            warmup = 50
            if len(full_df) > warmup:
                full_df = full_df.iloc[warmup:].reset_index(drop=True)
                
            data_dict[symbol] = full_df
            print(f"  [OK] {symbol} engineered. Shape: {full_df.shape}")
        except Exception as e:
            print(f"  [ERROR] Failed processing {symbol}: {e}")

    return data_dict

def train_agent(train_dict, epochs=50, rollout_size=512):
    """Train the Multi-Asset PPO Agent."""
    print("\n" + "="*60)
    print("  PHASE 2: TRAINING MULTI-ASSET PPO AGENT")
    print("="*60)
    
    env = MultiAssetTradingEnv(data_dict=train_dict)
    state_dim = env.obs_dim
    n_assets = env.n_assets
    
    print(f"  Trading {n_assets} assets.")
    print(f"  Features per asset: {env.n_features} -> {env.feature_cols}")
    print(f"  Observation Dimension: {state_dim}")
    print(f"  Epochs: {epochs}")
    
    agent = MultiAssetPPOAgent(
        n_assets=n_assets,
        features_per_asset=env.n_features,
        n_portfolio_features=env.n_portfolio_features,
        lr=1e-5
    )
    buffer = MultiAssetRolloutBuffer()
    
    for epoch in range(1, epochs + 1):
        state, _ = env.reset()
        done = False
        ep_reward = 0
        
        while not done:
            state_t = torch.FloatTensor(state).unsqueeze(0)
            with torch.no_grad():
                action, log_prob, value = agent.policy.act(state_t)
            
            action_np = action.squeeze(0).numpy()
            next_state, reward, term, trunc, info = env.step(action_np)
            done = term or trunc
            
            buffer.add(
                state_t.squeeze(0),
                action.squeeze(0),
                log_prob.squeeze(0),
                reward,
                done,
                value.squeeze()
            )
            
            state = next_state
            ep_reward += reward
            
            if len(buffer) >= rollout_size:
                agent.update(buffer)
                buffer.clear()
                
        if len(buffer) > 32:
            agent.update(buffer)
        buffer.clear()
        
        diag = env.get_diagnostics()
        print(f"  Epoch {epoch:02d} | Ret: {diag['total_return']:>7.2%} | "
              f"Sharpe: {diag['sharpe']:>6.3f} | DD: {diag['max_drawdown']:>6.2%} | "
              f"Trades/bar: {diag['trades_per_bar']:>4.1f}")
        
    # Save the model
    agent.save("multi_asset_ppo.pth")
    return agent

def backtest_agent(agent, test_dict):
    """Run an out-of-sample backtest with the trained agent."""
    print("\n" + "="*60)
    print("  PHASE 3: OUT-OF-SAMPLE BACKTEST")
    print("="*60)
    
    env = MultiAssetTradingEnv(data_dict=test_dict)
    state, _ = env.reset()
    done = False
    
    while not done:
        state_t = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            action, _, _ = agent.policy.act(state_t)
            
        action_np = action.squeeze(0).numpy()
        next_state, reward, term, trunc, info = env.step(action_np)
        done = term or trunc
        state = next_state
        
    diag = env.get_diagnostics()
    
    print("\n  === BACKTEST RESULTS ===")
    print(f"  Total Return   : {diag['total_return']:.2%}")
    print(f"  Sharpe Ratio   : {diag['sharpe']:.3f}")
    print(f"  Max Drawdown   : {diag['max_drawdown']:.2%}")
    print(f"  Trades/Bar     : {diag['trades_per_bar']:.2f}")
    print(f"  Avg Herfindahl : {diag['avg_herfindahl']:.3f}")
    print("\n  === AVERAGE WEIGHTS ===")
    
    for sym, w in diag['avg_weights'].items():
        print(f"    {sym:<8}: {w:.3f}")
        
    print("="*60 + "\n")

def main():
    parser = argparse.ArgumentParser(description="End-to-End Multi-Asset Pipeline")
    parser.add_argument('--portfolio', type=str, help='Path to portfolio.json')
    parser.add_argument('--assets', type=str, help='Comma-separated list of assets (e.g. BTC-USD,ETH-USD)')
    parser.add_argument("--epochs", type=int, default=200, help="Training epochs")
    parser.add_argument('--train-ratio', type=float, default=0.75, help='Train/Test split ratio')
    parser.add_argument('--mode', type=str, choices=['train', 'backtest', 'full'], default='full', help='Pipeline mode')
    parser.add_argument('--start', type=str, default='2023-01-01', help='Start date for fetching data')
    args = parser.parse_args()

    assets = get_assets(args)
    if not assets:
        print("ERROR: No assets specified. Provide --portfolio or --assets.")
        sys.exit(1)
        
    data_dict = fetch_and_engineer(assets, start_date=args.start)
    if len(data_dict) < 2:
        print("ERROR: Need at least 2 valid assets to run the multi-asset environment.")
        sys.exit(1)

    # Align Data
    min_len = min(len(df) for df in data_dict.values())
    split_idx = int(min_len * args.train_ratio)
    
    train_dict = {}
    test_dict = {}
    for sym, df in data_dict.items():
        # Keep only the last min_len rows to align all assets perfectly
        df_aligned = df.iloc[-min_len:].reset_index(drop=True)
        train_dict[sym] = df_aligned.iloc[:split_idx].reset_index(drop=True)
        test_dict[sym] = df_aligned.iloc[split_idx:].reset_index(drop=True)

    if args.mode in ['train', 'full']:
        agent = train_agent(train_dict, epochs=args.epochs)
    else:
        # Load existing model if just backtesting
        print("\nLoading pre-trained model for backtesting...")
        env = MultiAssetTradingEnv(data_dict=test_dict)
        agent = MultiAssetPPOAgent(
            n_assets=env.n_assets,
            features_per_asset=env.n_features,
            n_portfolio_features=env.n_portfolio_features
        )
        if os.path.exists("multi_asset_ppo.pth"):
            agent.load("multi_asset_ppo.pth")
        else:
            print("WARNING: multi_asset_ppo.pth not found, using random weights.")

    if args.mode in ['backtest', 'full']:
        backtest_agent(agent, test_dict)

if __name__ == '__main__':
    main()
