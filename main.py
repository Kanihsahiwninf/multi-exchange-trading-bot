"""
main.py -- Signal-Driven PPO Trading System (v4)
==================================================
CLI entry point for training, backtesting, and baseline diagnostics.

Pipeline:
    1. Load OHLCV data (smart path resolution)
    2. Feature engineering (momentum + mean-reversion + trend + vol + composites)
    3. Signal diagnostics gate (IC validation, soft threshold)
    4. Train PPO (discrete actions, configurable epochs)
    5. Backtest with full diagnostics

Usage:
    python main.py --data features_data.csv --epochs 50 --mode full
    python main.py --data features_data.csv --mode backtest --model ppo_agent_best.pth
    python main.py --data features_data.csv --mode baseline
    python main.py --data features_data.csv --epochs 50 --exploration --cost 0.0002
"""

import pandas as pd
import numpy as np
import argparse
import os
import sys
import torch

from data_processor import DataProcessor
from feature_engineer import FeatureEngineer
from signal_diagnostics import run_signal_gate
from rl_agent import TradingEnv, PPOAgent, RolloutBuffer
from backtester import Backtester


# ===========================================================
#  FEATURE PIPELINE
# ===========================================================

def build_features(df: pd.DataFrame, train_ratio: float = 0.75) -> pd.DataFrame:
    """
    Feature engineering + signal validation gate.
    Returns DataFrame with only IC-validated z-scored features.
    """
    # Ensure log_ret exists
    if 'log_ret' not in df.columns:
        df['log_ret'] = np.log(df['close'] / df['close'].shift(1)).fillna(0)

    print("  Computing features...")
    fe = FeatureEngineer(df)
    full_df = fe.compute_all()
    full_df = full_df.fillna(0)

    # Remove warmup rows
    warmup = 200
    if len(full_df) > warmup:
        full_df = full_df.iloc[warmup:].reset_index(drop=True)

    z_cols = fe.get_z_columns()
    print(f"  Features: {len(fe.get_feature_columns())} raw, {len(z_cols)} z-scored")
    print(f"  Dataset: {len(full_df):,} bars after warmup")

    # Signal diagnostics gate (on training portion only)
    split_idx = int(len(full_df) * train_ratio)
    train_portion = full_df.iloc[:split_idx]

    print("\n  Running signal validation gate (soft: |IC|>0.01, p<0.10)...")
    passed_z_cols = run_signal_gate(
        train_portion,
        z_cols,
        forward_return_col='log_ret',
        ic_threshold=0.01,
        p_threshold=0.10,
        halt_on_no_alpha=False,
    )

    # Guarantee minimum 5 features — if fewer pass, keep top-5 by |IC|
    if len(passed_z_cols) < 5 and len(z_cols) >= 5:
        from signal_diagnostics import compute_feature_diagnostics
        diag_df, _ = compute_feature_diagnostics(
            train_portion, z_cols, forward_return_col='log_ret',
            ic_threshold=0.0, p_threshold=1.0,
        )
        if len(diag_df) > 0:
            top_features = diag_df.nlargest(5, 'abs_ic')['feature'].tolist()
            for f in top_features:
                if f not in passed_z_cols:
                    passed_z_cols.append(f)
            print(f"  Boosted to {len(passed_z_cols)} features (min-5 guarantee)")

    # Filter to passed features + OHLCV
    ohlcv = ['open', 'high', 'low', 'close', 'volume', 'log_ret']
    keep = [c for c in ohlcv if c in full_df.columns] + passed_z_cols
    keep = [c for c in keep if c in full_df.columns]
    filtered = full_df[keep].copy()

    print(f"  Retained {len(passed_z_cols)} z-features after IC validation")
    return filtered


# ===========================================================
#  TRAINING
# ===========================================================

def train(
    full_df: pd.DataFrame,
    epochs: int = 50,
    rollout_size: int = 4096,
    train_ratio: float = 0.75,
    cost_rate: float = 0.0025,
    exploration: bool = False,
):
    """Train PPO with discrete actions, no early stopping."""

    split_idx = int(len(full_df) * train_ratio)
    train_df = full_df.iloc[:split_idx].copy().reset_index(drop=True)
    test_df = full_df.iloc[split_idx:].copy().reset_index(drop=True)

    activity_bonus = 0.001 if exploration else 0.0
    entropy_coef = 0.02 if exploration else 0.001

    print(f"\n{'='*75}")
    print(f"  TRAINING  (v4 Audited PPO)")
    print(f"{'='*75}")
    print(f"  Train: {len(train_df):,}  Test: {len(test_df):,}  Epochs: {epochs}")
    print(f"  Actions: discrete {{-1, 0, +1}}  Rollout: {rollout_size}")
    print(f"  Costs: {cost_rate*100:.3f}% combined  Min hold: 3 bars")
    if exploration:
        print(f"  EXPLORATION MODE: activity_bonus={activity_bonus}, entropy={entropy_coef}")
    print(f"{'='*75}\n")

    env = TradingEnv(train_df, cost_rate=cost_rate, activity_bonus=activity_bonus)
    state_dim = env.observation_space.shape[0]
    print(f"  State dim: {state_dim}")

    agent = PPOAgent(
        state_dim=state_dim,
        lr=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        eps_clip=0.2,
        K_epochs=10,
        entropy_coef=entropy_coef,
        vf_coef=0.5,
        max_grad_norm=0.5,
        minibatch_size=256,
    )

    buffer = RolloutBuffer()
    best_sharpe = float('-inf')

    hdr = (
        f"{'Ep':>4} | {'Reward':>9} | "
        f"{'Return':>8} {'MaxDD':>7} {'Sharpe':>7} | "
        f"{'Tr/Day':>6} {'AvgHold':>7} {'Exp%':>5} | "
        f"{'Act[S,F,L]':>14} | Status"
    )
    print(hdr)
    print("-" * len(hdr))

    for epoch in range(1, epochs + 1):
        state, _ = env.reset()
        done = False
        ep_reward = 0.0

        while not done:
            state_t = torch.FloatTensor(state).unsqueeze(0)
            action, log_prob, value = agent.policy_old.act(state_t)

            next_state, reward, terminated, truncated, info = env.step(action.item())
            done = terminated or truncated

            buffer.add(
                state_t.squeeze(0),
                action.squeeze(0),
                log_prob.squeeze(0),
                reward,
                done,
                value.squeeze(),
            )

            state = next_state
            ep_reward += reward

            if len(buffer) >= rollout_size:
                agent.update(buffer)
                buffer.clear()

        # Flush remaining
        if len(buffer) > 32:
            agent.update(buffer)
        buffer.clear()

        # Diagnostics
        diag = env.get_diagnostics()
        status = ""
        if diag['sharpe'] > best_sharpe:
            best_sharpe = diag['sharpe']
            torch.save(agent.policy.state_dict(), "ppo_agent_best.pth")
            status = "* best"

        ad = diag['action_dist']
        # Compute mean |reward| for this epoch
        mean_abs_reward = np.mean(np.abs(env.reward_history)) if hasattr(env, 'reward_history') and env.reward_history else 0.0
        print(
            f"{epoch:>4} | "
            f"{ep_reward:>9.3f} | "
            f"{diag['total_return']:>7.2%} {diag['max_drawdown']:>6.2%} {diag['sharpe']:>7.3f} | "
            f"{diag['trades_per_day']:>6.1f} {diag['avg_holding_bars']:>7.1f} {diag['avg_exposure']:>4.1%} | "
            f"[{ad[0]:.0%},{ad[1]:.0%},{ad[2]:.0%}] | "
            f"r={mean_abs_reward:.3f} {status}"
        )

    # Save final
    torch.save(agent.policy.state_dict(), "ppo_agent.pth")
    print(f"\n  Model saved: ppo_agent.pth")
    if os.path.exists("ppo_agent_best.pth"):
        print(f"  Best model:  ppo_agent_best.pth (Sharpe={best_sharpe:.3f})")

    # Final diagnostic
    _print_summary(diag, epochs)
    return agent, train_df, test_df


def _print_summary(diag, epochs):
    print(f"\n{'='*60}")
    print("  TRAINING SUMMARY")
    print(f"{'='*60}")
    print(f"  Epochs:         {epochs}")
    print(f"  Final Sharpe:   {diag['sharpe']:.3f}")
    print(f"  Final Return:   {diag['total_return']:.2%}")
    print(f"  Max Drawdown:   {diag['max_drawdown']:.2%}")
    print(f"  Trades/Day:     {diag['trades_per_day']:.1f}")
    print(f"  Avg Holding:    {diag['avg_holding_bars']:.1f} bars")
    print(f"  Avg Exposure:   {diag['avg_exposure']:.2%}")

    if diag['sharpe'] < 0:
        print("\n  *** SHARPE < 0 AFTER TRAINING ***")
        print("  Signal insufficient or environment dynamics unstable.")
    elif diag['sharpe'] < 0.5:
        print("\n  Sharpe positive but below 0.5 target. May need more signal.")
    else:
        print(f"\n  Sharpe {diag['sharpe']:.3f} -- meets target range (0.5-1.2)")

    if diag['trades_per_day'] > 5:
        print(f"  WARNING: {diag['trades_per_day']:.1f} trades/day > 5 target")
    else:
        print(f"  Trades/day OK: {diag['trades_per_day']:.1f} (<= 5)")

    print(f"{'='*60}\n")


# ===========================================================
#  BACKTEST
# ===========================================================

def backtest(full_df: pd.DataFrame, model_path: str = "ppo_agent.pth", train_ratio: float = 0.75):
    split_idx = int(len(full_df) * train_ratio)
    test_df = full_df.iloc[split_idx:].copy().reset_index(drop=True)

    print(f"\n{'='*60}")
    print(f"  OUT-OF-SAMPLE BACKTEST")
    print(f"{'='*60}")
    print(f"  Test: {len(test_df):,} bars")

    env = TradingEnv(test_df)
    state_dim = env.observation_space.shape[0]
    agent = PPOAgent(state_dim=state_dim)

    # Load model
    for path in [model_path, "ppo_agent_best.pth", "ppo_agent.pth"]:
        if os.path.exists(path):
            agent.policy.load_state_dict(torch.load(path, weights_only=True))
            agent.policy_old.load_state_dict(agent.policy.state_dict())
            print(f"  Loaded: {path}")
            break
    else:
        print("  WARNING: No saved model. Using random weights.")

    agent.policy.eval()

    bt = Backtester(initial_balance=10000)
    bt.run_backtest(env, agent)

    metrics = bt.calculate_metrics()
    print(f"\n{'='*60}")
    print("  PERFORMANCE")
    print(f"{'='*60}")
    for k, v in metrics.items():
        if isinstance(v, float):
            if 'Return' in k or 'Drawdown' in k or 'Rate' in k or 'Exposure' in k:
                print(f"  {k:<25}: {v:>10.2%}")
            elif 'Value' in k:
                print(f"  {k:<25}: ${v:>10,.2f}")
            else:
                print(f"  {k:<25}: {v:>10.4f}")

    bt.print_comparison()

    warnings_list = bt.run_sanity_checks()
    if warnings_list:
        for w in warnings_list:
            print(f"  {w}")
    else:
        print("  All sanity checks passed")

    bt.plot_results("backtest_result.png")
    print(f"{'='*60}\n")
    return metrics


# ===========================================================
#  PATH RESOLUTION
# ===========================================================

def _resolve_data_path(path: str) -> str:
    """Try multiple locations for the data file."""
    candidates = [
        path,
        os.path.join("data", "processed", os.path.basename(path)),
        os.path.join("data", os.path.basename(path)),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return path  # let it fail with original path for clear error


# ===========================================================
#  MAIN
# ===========================================================

def main():
    parser = argparse.ArgumentParser(description='Signal-Driven PPO Trading System v4')
    parser.add_argument('--data', type=str, default=None, help='Path to OHLCV CSV')
    parser.add_argument('--epochs', type=int, default=50, help='Training epochs')
    parser.add_argument('--mode', type=str, default='train',
                        choices=['train', 'backtest', 'full', 'baseline'])
    parser.add_argument('--model', type=str, default='ppo_agent.pth')
    parser.add_argument('--train-ratio', type=float, default=0.75, dest='train_ratio')
    parser.add_argument('--rollout-size', type=int, default=4096, dest='rollout_size')
    parser.add_argument('--cost', type=float, default=0.0025,
                        help='Transaction cost rate (default 0.0025 = 0.25%%)')
    parser.add_argument('--exploration', action='store_true',
                        help='Enable exploration mode (activity bonus + higher entropy)')
    parser.add_argument('--portfolio', type=str, default=None, help='Path to portfolio.json for Multi-Asset')
    parser.add_argument('--assets', type=str, default=None, help='Comma-separated assets for Multi-Asset')
    args = parser.parse_args()

    # Delegate to run_everything.py if multi-asset arguments are provided
    if args.portfolio or args.assets:
        print("\n  [INFO] Multi-asset mode requested. Delegating to run_everything.py...")
        cmd = [sys.executable, "run_everything.py"]
        if args.portfolio:
            cmd.extend(["--portfolio", args.portfolio])
        if args.assets:
            cmd.extend(["--assets", args.assets])
        cmd.extend(["--epochs", str(args.epochs), "--mode", args.mode, "--train-ratio", str(args.train_ratio)])
        os.execv(sys.executable, cmd)
        return

    print("\n" + "=" * 60)
    print("  SIGNAL-DRIVEN PPO TRADING SYSTEM v4")
    print("=" * 60)

    # Resolve data path (auto-fetch if missing)
    if args.data:
        resolved = _resolve_data_path(args.data)
        if os.path.exists(resolved):
            print(f"  Loading: {resolved}")
        else:
            print(f"  '{args.data}' not found locally. Auto-fetching via yfinance...")
            try:
                from fetch_data import fetch_and_save
                resolved = fetch_and_save(
                    symbol="BTC-USD", interval="1h",
                    start="2025-01-01", output=args.data,
                )
            except Exception as e:
                print(f"  ERROR: Auto-fetch failed: {e}")
                print(f"  Run manually: python fetch_data.py --symbol BTC-USD")
                sys.exit(1)
    else:
        print("  ERROR: --data required. Provide OHLCV CSV file.")
        print("  Quick start: python fetch_data.py")
        sys.exit(1)

    # Load data
    dp = DataProcessor()
    dp.load_data(resolved)
    df = dp.get_processed_data()
    print(f"  Raw data: {len(df):,} bars")

    # Auto-resample to 1H if sub-hourly data detected
    if 'timestamp' in df.columns or (hasattr(df.index, 'freq') and df.index.freq):
        ts = df.index if hasattr(df.index, 'freq') else pd.to_datetime(df['timestamp'] if 'timestamp' in df.columns else df.index)
        if len(ts) > 3:
            median_delta = pd.Series(ts).diff().dropna().median()
            if median_delta < pd.Timedelta(hours=1):
                print(f"  Detected sub-hourly data ({median_delta}). Resampling to 1H...")
                if 'timestamp' in df.columns:
                    df = df.set_index(pd.to_datetime(df['timestamp']))
                    df = df.drop(columns=['timestamp'], errors='ignore')
                df = df.resample('1h').agg({
                    'open': 'first', 'high': 'max', 'low': 'min',
                    'close': 'last', 'volume': 'sum',
                }).dropna(subset=['close'])
                df = df.reset_index()
                df.rename(columns={'index': 'timestamp'}, inplace=True)
                print(f"  After resampling: {len(df):,} bars")
                dp.data = df

    # Baseline mode — no RL, just rule-based test
    if args.mode == 'baseline':
        from momentum_baseline import run_momentum_baseline
        run_momentum_baseline(df, cost_rate=args.cost)
        return

    # Feature engineering + signal gate
    full_df = build_features(df, train_ratio=args.train_ratio)

    # Execute
    if args.mode in ('train', 'full'):
        agent, train_df, test_df = train(
            full_df,
            epochs=args.epochs,
            rollout_size=args.rollout_size,
            train_ratio=args.train_ratio,
            cost_rate=args.cost,
            exploration=args.exploration,
        )

    if args.mode in ('backtest', 'full'):
        backtest(full_df, model_path=args.model, train_ratio=args.train_ratio)


if __name__ == "__main__":
    main()
