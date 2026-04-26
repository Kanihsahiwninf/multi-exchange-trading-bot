"""Quick diagnostic to test env creation and first step."""
import sys, os
sys.path.insert(0, '.')

from run_everything import fetch_and_engineer
data = fetch_and_engineer(['BTC-USD','ETH-USD'])
print(f'Assets: {list(data.keys())}')
for k, v in data.items():
    z_cols = [c for c in v.columns if c.endswith('_z')]
    print(f'  {k}: shape={v.shape}, z_cols({len(z_cols)})={z_cols[:10]}')

# Test env creation
from multi_asset_env import MultiAssetTradingEnv
min_len = min(len(df) for df in data.values())
split_idx = int(min_len * 0.75)
train_dict = {}
for sym, df in data.items():
    df_aligned = df.iloc[-min_len:].reset_index(drop=True)
    train_dict[sym] = df_aligned.iloc[:split_idx].reset_index(drop=True)

print(f'Train dict sizes: {[(k,len(v)) for k,v in train_dict.items()]}')
env = MultiAssetTradingEnv(data_dict=train_dict)
print(f'Env OK. obs_dim={env.obs_dim}, features={env.feature_cols}, n_features={env.n_features}')

# Test one step
import numpy as np
obs, info = env.reset()
print(f'Reset OK. obs shape={obs.shape}')
action = np.array([0.1, 0.1])
obs2, reward, term, trunc, info2 = env.step(action)
print(f'Step OK. reward={reward:.5f}, cost={info2["cost"]:.5f}, portfolio_return={info2["portfolio_return"]:.5f}')
print(f'Weights after step: {info2["weights"]}')
print('ALL DIAGNOSTICS PASSED')
