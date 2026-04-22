"""Smoke test: verify full pipeline works end-to-end."""
import pandas as pd
import numpy as np
import torch
from feature_engineer import FeatureEngineer
from signal_diagnostics import run_signal_gate
from rl_agent import TradingEnv, PPOAgent, RolloutBuffer

# Load data
df = pd.read_csv('test_sample.csv')
df['log_ret'] = np.log(df['close'] / df['close'].shift(1)).fillna(0)
print(f"Data: {len(df)} bars")

# Features
fe = FeatureEngineer(df)
full = fe.compute_all().fillna(0).iloc[200:].reset_index(drop=True)
z_cols = fe.get_z_columns()
print(f"Features: {len(z_cols)} z-cols, {len(full)} bars after warmup")

# Signal gate (on training portion)
split = int(len(full) * 0.75)
passed = run_signal_gate(full.iloc[:split], z_cols, halt_on_no_alpha=False)
print(f"Passed IC gate: {len(passed)} features")

# Env
env = TradingEnv(full)
obs, _ = env.reset()
print(f"Obs dim: {len(obs)}")
print(f"Action space: {env.action_space}")

# Quick 2-epoch train
agent = PPOAgent(state_dim=len(obs))
buf = RolloutBuffer()

for ep in range(1, 3):
    state, _ = env.reset()
    done = False
    ep_r = 0
    while not done:
        st = torch.FloatTensor(state).unsqueeze(0)
        act, lp, val = agent.policy_old.act(st)
        ns, r, term, trunc, info = env.step(act.item())
        buf.add(st.squeeze(0), act.squeeze(0), lp.squeeze(0), r, term or trunc, val.squeeze())
        state = ns
        ep_r += r
        done = term or trunc
        if len(buf) >= 256:
            agent.update(buf)
            buf.clear()
    if len(buf) > 10:
        agent.update(buf)
    buf.clear()

    d = env.get_diagnostics()
    print(f"Ep{ep}: R={ep_r:.2f} Ret={d['total_return']:.2%} DD={d['max_drawdown']:.2%} "
          f"Sharpe={d['sharpe']:.2f} Tr/d={d['trades_per_day']:.1f} "
          f"Act=[{d['action_dist'][0]:.0%},{d['action_dist'][1]:.0%},{d['action_dist'][2]:.0%}]")

print("\nSMOKE TEST PASSED - v3 pipeline operational")
