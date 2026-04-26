"""
multi_asset_env.py -- N-Asset Portfolio Trading Environment
=============================================================
Gymnasium environment for multi-asset portfolio management.

State:  [asset_1_features, ..., asset_N_features, portfolio_state]
Action: continuous weights w ∈ [-1, 1]^N (normalized to sum ≤ 1)

Portfolio dynamics:
    V_t = V_{t-1} * (1 + Σ w_i * r_i,t - Σ cost_i,t)
    cost_i,t = |w_i,t - w_i,t-1| * cost_rate_i

Reward shaping:
    - Sharpe contribution (risk-adjusted return)
    - Diversification bonus (low Herfindahl = good)
    - Correlation penalty (same-direction on correlated assets = bad)
    - Turnover penalty (don't overtrade)
    - Drawdown penalty (protect capital)
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from collections import deque
import logging

logger = logging.getLogger(__name__)


class MultiAssetTradingEnv(gym.Env):
    """N-asset portfolio environment with diversification rewards.

    Key properties:
      - Multiplicative portfolio dynamics
      - Continuous action space: weight per asset
      - Diversification-aware reward shaping
      - Per-asset cost models
      - Portfolio-level risk constraints
    """

    def __init__(
        self,
        data_dict: Dict[str, pd.DataFrame],
        cost_rates: Optional[Dict[str, float]] = None,
        initial_balance: float = 100000.0,
        # Reward parameters
        reward_clip: float = 2.0,
        reward_vol_window: int = 50,
        # Risk parameters
        max_drawdown: float = 0.20,
        vol_target: float = 0.25,
        # Diversification incentives
        diversification_bonus: float = 0.005,
        correlation_penalty: float = 0.002,
        turnover_penalty: float = 0.001,
        # Feature config
        n_features_per_asset: int = 20,
    ):
        super().__init__()

        # Build aligned data matrix
        self.asset_names = sorted(data_dict.keys())
        self.n_assets = len(self.asset_names)

        if self.n_assets < 2:
            raise ValueError("MultiAssetTradingEnv requires at least 2 assets")

        # Align all assets to common timestamps
        self._align_data(data_dict)

        # Cost rates per asset
        if cost_rates is None:
            self.cost_rates = np.full(self.n_assets, 0.0025)
        else:
            self.cost_rates = np.array([
                cost_rates.get(name, 0.0025) for name in self.asset_names
            ])

        # Determine feature columns
        big_5 = ['rsi_z', 'vol_24h_z', 'macd_hist_z', 'log_ret_z', 'vol_zscore_z']
        sample_df = data_dict[self.asset_names[0]]
        self.feature_cols = [c for c in big_5 if c in sample_df.columns]
        
        # Fallback if big_5 are missing
        if not self.feature_cols:
            exclude = ['timestamp', 'date', 'open', 'high', 'low', 'close', 'volume', 'log_ret']
            self.feature_cols = [c for c in sample_df.columns if c not in exclude][:5]
            
        self.n_features = len(self.feature_cols)

        # Portfolio state features: weights(N) + drawdown(1) + vol(1) + time(1)
        self.n_portfolio_features = self.n_assets + 3

        # Total observation dimension
        self.obs_dim = self.n_assets * self.n_features + self.n_portfolio_features
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )

        # Action space: continuous weights per asset
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.n_assets,), dtype=np.float32
        )

        # Parameters
        self.initial_balance = initial_balance
        self.reward_clip = reward_clip
        self.reward_vol_window = reward_vol_window
        self.max_drawdown = max_drawdown
        self.vol_target = vol_target
        self.diversification_bonus = diversification_bonus
        self.correlation_penalty = correlation_penalty
        self.turnover_penalty = turnover_penalty

        # Precompute correlation matrix
        self._compute_correlation_matrix()

        self.reset()

    def _align_data(self, data_dict: Dict[str, pd.DataFrame]):
        """Align all assets to common index and precompute returns."""
        # Find common length (minimum across all assets)
        min_len = min(len(df) for df in data_dict.values())
        self.n_steps = min_len

        # Store aligned data and returns
        self.asset_data = {}
        self.asset_returns = np.zeros((self.n_steps, self.n_assets))

        for i, name in enumerate(self.asset_names):
            df = data_dict[name].reset_index(drop=True).fillna(0)
            df = df.iloc[:self.n_steps].copy()
            self.asset_data[name] = df

            prices = df['close'].values.astype(np.float64)
            returns = np.zeros(len(prices))
            returns[1:] = prices[1:] / (prices[:-1] + 1e-12) - 1.0
            returns = np.clip(returns, -0.99, 0.99)
            self.asset_returns[:, i] = returns

    def _compute_correlation_matrix(self):
        """Precompute asset correlation matrix for reward shaping."""
        # Use last 500 bars or all available
        lookback = min(500, self.n_steps)
        recent_returns = self.asset_returns[-lookback:]

        if recent_returns.shape[0] > 10:
            self.corr_matrix = np.corrcoef(recent_returns.T)
        else:
            self.corr_matrix = np.eye(self.n_assets)

        # Identify high-correlation pairs
        self.high_corr_pairs = []
        for i in range(self.n_assets):
            for j in range(i + 1, self.n_assets):
                if abs(self.corr_matrix[i, j]) > 0.5:
                    self.high_corr_pairs.append((i, j, self.corr_matrix[i, j]))

    def reset(self, seed=None):
        super().reset(seed=seed)
        self.current_step = 0

        # Portfolio state
        self.portfolio_value = self.initial_balance
        self.peak_value = self.initial_balance
        self.current_weights = np.zeros(self.n_assets)
        self.prev_weights = np.zeros(self.n_assets)

        # Rolling returns for reward normalization
        self.portfolio_returns_history = deque(maxlen=self.reward_vol_window)

        # History for diagnostics
        self.portfolio_history = [self.initial_balance]
        self.weight_history = [np.zeros(self.n_assets)]
        self.reward_history = []
        self.trade_count = 0

        return self._get_observation(), {}

    def _get_observation(self) -> np.ndarray:
        """Build observation: all asset features + portfolio state."""
        obs_parts = []

        # Per-asset features
        for name in self.asset_names:
            df = self.asset_data[name]
            row = df.iloc[self.current_step]
            feats = row[self.feature_cols].values.astype(np.float32)
            obs_parts.append(feats)

        # Portfolio state
        dd = (self.peak_value - self.portfolio_value) / (self.peak_value + 1e-8)
        port_vol = np.std(list(self.portfolio_returns_history)) if len(self.portfolio_returns_history) >= 3 else 0.01
        time_frac = self.current_step / (self.n_steps + 1e-8)

        portfolio_state = np.concatenate([
            self.current_weights.astype(np.float32),
            np.array([dd, port_vol * 100, time_frac], dtype=np.float32),
        ])
        obs_parts.append(portfolio_state)

        obs = np.concatenate(obs_parts)
        obs = np.nan_to_num(obs, nan=0.0, posinf=5.0, neginf=-5.0)
        return obs.astype(np.float32)

    def step(self, action: np.ndarray):
        """Execute one step with multi-asset portfolio.

        Action: raw weights from policy → normalized and constrained
        """
        # ── Process action → target weights ──────────────
        raw_weights = np.array(action, dtype=np.float64)

        # Softmax-like normalization: scale to sum ≤ 1
        abs_sum = np.sum(np.abs(raw_weights))
        if abs_sum > 1.0:
            target_weights = raw_weights / abs_sum
        else:
            target_weights = raw_weights

        # Record previous weights for cost computation
        self.prev_weights = self.current_weights.copy()
        
        # SQUELCH: Ignore tiny changes to prevent overtrading noise
        weight_changes = np.abs(target_weights - self.prev_weights)
        target_weights[weight_changes < 0.30] = self.prev_weights[weight_changes < 0.30]
        
        self.current_weights = target_weights

        # Track trades
        weight_changes = np.abs(target_weights - self.prev_weights)
        if np.sum(weight_changes) > 0.01:
            self.trade_count += 1

        # ── Step forward ─────────────────────────────────
        self.current_step += 1
        terminated = self.current_step >= self.n_steps - 1

        # Asset returns this bar
        if not terminated:
            r_t = self.asset_returns[self.current_step]
        else:
            r_t = np.zeros(self.n_assets)

        # ── Portfolio update ─────────────────────────────
        # Gross return from positions
        position_return = np.sum(self.prev_weights * r_t)

        # Transaction costs (per asset)
        total_cost = np.sum(weight_changes * self.cost_rates)

        # Growth factor
        growth = 1.0 + position_return - total_cost
        growth = max(growth, 0.01)  # Floor at 1%

        self.portfolio_value *= growth
        port_return = growth - 1.0

        # Update peak
        if self.portfolio_value > self.peak_value:
            self.peak_value = self.portfolio_value
        current_dd = (self.peak_value - self.portfolio_value) / (self.peak_value + 1e-8)

        self.portfolio_returns_history.append(port_return)

        # ── REWARD COMPUTATION ───────────────────────────
        reward = self._compute_reward(
            port_return, target_weights, weight_changes, current_dd, total_cost
        )

        if self.current_step == 100:
            print(f"  [Diag] Step 100 | Cost: {total_cost:.5f} | Raw Return: {port_return:.5f}")

        # ── Emergency deleveraging ───────────────────────
        if current_dd > self.max_drawdown:
            self.current_weights *= 0.5
            reward -= 0.5

        # ── Record history ───────────────────────────────
        self.portfolio_history.append(self.portfolio_value)
        self.weight_history.append(self.current_weights.copy())
        self.reward_history.append(reward)

        info = {
            'portfolio_value': self.portfolio_value,
            'drawdown': current_dd,
            'weights': self.current_weights.copy(),
            'portfolio_return': port_return,
            'cost': total_cost,
        }

        obs = self._get_observation() if not terminated else np.zeros(self.obs_dim, dtype=np.float32)
        return obs, reward, terminated, False, info

    def _compute_reward(
        self,
        port_return: float,
        weights: np.ndarray,
        weight_changes: np.ndarray,
        current_dd: float,
        total_cost: float,
    ) -> float:
        """Multi-objective reward shaping for portfolio management.

        Components:
        1. Base Return (Net of fees) + Hold Bonus
        2. Sharpe contribution (risk-adjusted return)
        3. Diversification bonus (low concentration)
        4. Correlation penalty (same-direction on correlated assets)
        5. Drawdown penalty (capital protection)
        """
        # 1. Base Return (Net of fees) + Hold Bonus
        turnover = np.sum(weight_changes)
        hold_bonus = 0.005 if turnover == 0 else 0.0
        base_reward = port_return - (2 * total_cost) + hold_bonus

        # 2. Sharpe contribution
        rolling_vol = np.std(list(self.portfolio_returns_history)) if len(self.portfolio_returns_history) >= 3 else 0.01
        rolling_vol = max(rolling_vol, 0.0001)
        sharpe_reward = base_reward / rolling_vol

        # 3. Diversification bonus
        abs_weights = np.abs(weights)
        weight_sum = np.sum(abs_weights)
        if weight_sum > 0.01:
            herfindahl = np.sum((abs_weights / (weight_sum + 1e-10)) ** 2)
            divers_bonus = (1.0 - herfindahl) * self.diversification_bonus
        else:
            divers_bonus = 0.0

        # 4. Correlation penalty
        corr_penalty = 0.0
        for i, j, corr in self.high_corr_pairs:
            if weights[i] * weights[j] > 0 and abs(corr) > 0.5:
                corr_penalty -= self.correlation_penalty * abs(corr)

        # 5. Drawdown penalty
        dd_penalty = 0.0
        if current_dd > 0.10:
            dd_penalty = -0.01 * (current_dd - 0.10)

        # Combine
        reward = sharpe_reward + divers_bonus + corr_penalty + dd_penalty
        reward = float(np.clip(reward, -self.reward_clip, self.reward_clip))
        return reward

    def get_diagnostics(self) -> Dict:
        """Episode diagnostics for multi-asset portfolio."""
        port_vals = np.array(self.portfolio_history)
        rets = np.diff(port_vals) / (port_vals[:-1] + 1e-8) if len(port_vals) > 1 else np.array([0.0])

        mean_ret = np.mean(rets)
        std_ret = np.std(rets) + 1e-9
        ann = np.sqrt(24 * 365)

        total_return = (self.portfolio_value / self.initial_balance) - 1
        max_dd = (self.peak_value - np.min(port_vals)) / (self.peak_value + 1e-8)

        # Average weights
        weight_arr = np.array(self.weight_history)
        avg_weights = np.mean(np.abs(weight_arr), axis=0)
        avg_exposure = np.mean(np.sum(np.abs(weight_arr), axis=1))

        # Weight concentration (average Herfindahl)
        hhi_series = []
        for w in weight_arr:
            abs_w = np.abs(w)
            s = np.sum(abs_w)
            if s > 0.01:
                hhi_series.append(np.sum((abs_w / s) ** 2))
        avg_hhi = np.mean(hhi_series) if hhi_series else 1.0

        return {
            'final_value': self.portfolio_value,
            'total_return': total_return,
            'max_drawdown': max_dd,
            'sharpe': (mean_ret / std_ret) * ann,
            'trade_count': self.trade_count,
            'trades_per_bar': self.trade_count / max(len(rets), 1),
            'avg_exposure': avg_exposure,
            'avg_herfindahl': avg_hhi,
            'avg_weights': {name: w for name, w in zip(self.asset_names, avg_weights)},
            'n_steps': len(rets),
        }
