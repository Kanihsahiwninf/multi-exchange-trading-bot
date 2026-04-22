"""
rl_agent.py -- Audited PPO Trading Engine (v4)
==============================================
Mathematically verified multiplicative portfolio dynamics.
Discrete action space {-1, 0, +1}.
Minimum holding period = 3 bars.

Portfolio update (EXACT):
    V_t = V_{t-1} * (1 + a_{t-1} * r_t - cost_t)
    cost_t = |a_t - a_{t-1}| * cost_rate
    r_t = close_t / close_{t-1} - 1

Reward:
    raw_strategy_return = a_{t-1} * r_t - cost_t
    reward = raw_strategy_return / rolling_std(r_t, 50)
    reward = clip(reward, -5, 5)

Survival:
    If V_t < 0.2 * V_peak -> force flat, soft penalty
    If V_t <= 0 -> raise exception
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import pandas as pd
from typing import Dict
from collections import deque


# =====================================================================
#  TRADING ENVIRONMENT — Multiplicative Portfolio, Discrete Actions
# =====================================================================

class TradingEnv(gym.Env):
    """
    Mathematically correct trading environment.

    Key properties:
      - Pure multiplicative portfolio dynamics (no shares/cash tracking)
      - Discrete action space: {-1, 0, +1}
      - 3-bar minimum holding period
      - Bounded reward clipped to [-5, 5]
      - Transaction cost 0.2% + slippage 0.05%
    """

    # Action mapping: index -> position
    ACTION_MAP = {0: -1.0, 1: 0.0, 2: 1.0}

    def __init__(
        self,
        df: pd.DataFrame,
        initial_balance: float = 10000.0,
        cost_rate: float = 0.0025,           # 0.25% total (tc + slip)
        # Reward parameters
        reward_clip: float = 5.0,            # reward clipping bound
        reward_vol_window: int = 50,         # rolling window for reward normalization
        # Position constraints
        min_holding_bars: int = 3,           # minimum holding before change
        # Survival
        survival_threshold: float = 0.2,     # force flat if V < this * V_peak
        survival_penalty: float = -0.5,      # soft penalty when survival triggers
        # Exploration
        activity_bonus: float = 0.0,         # reward for taking positions (exploration)
    ):
        super().__init__()

        self.df = df.reset_index(drop=True).fillna(0)
        self.exclude_cols = [
            'timestamp', 'date', 'open', 'high', 'low', 'close', 'volume',
            'regime_pred', 'log_ret',
        ]
        self.feature_cols = [c for c in self.df.columns if c not in self.exclude_cols]
        self.price_col = 'close'

        # Precompute asset returns: r_t = close_t / close_{t-1} - 1
        prices = self.df[self.price_col].values.astype(np.float64)
        self.asset_returns = np.zeros(len(prices))
        self.asset_returns[1:] = prices[1:] / (prices[:-1] + 1e-12) - 1.0

        # Clip r_t < -1 to -0.99 (can't lose more than 99%)
        self.asset_returns = np.clip(self.asset_returns, -0.99, 0.99)

        # Sanity check: hourly crypto should not have |r| > 50%
        n_extreme = np.sum(np.abs(self.asset_returns) > 0.50)
        if n_extreme > 0:
            print(f"  ENV WARNING: {n_extreme} bars have |return| > 50%. Clipping to +/-50%.")
            self.asset_returns = np.clip(self.asset_returns, -0.50, 0.50)

        # Discrete action space: 0=-1(short), 1=0(flat), 2=+1(long)
        self.action_space = spaces.Discrete(3)

        # Observation: market features + 4 portfolio state vars
        self.n_portfolio_features = 4
        self.obs_dim = len(self.feature_cols) + self.n_portfolio_features
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )

        # Parameters
        self.initial_balance = initial_balance
        self.cost_rate = cost_rate
        self.reward_clip = reward_clip
        self.reward_vol_window = reward_vol_window
        self.min_holding_bars = min_holding_bars
        self.survival_threshold = survival_threshold
        self.survival_penalty = survival_penalty
        self.activity_bonus = activity_bonus

        self.reset()

    def reset(self, seed=None):
        super().reset(seed=seed)
        self.current_step = 0

        # Portfolio state
        self.portfolio_value = self.initial_balance
        self.peak_value = self.initial_balance
        self.current_position = 0.0    # in {-1, 0, +1}
        self.prev_position = 0.0

        # Holding time
        self.bars_in_position = 0

        # Rolling asset returns for reward normalization
        self.asset_returns_history = deque(maxlen=self.reward_vol_window)

        # Survival state
        self.survival_mode = False

        # Episode history for diagnostics
        self.portfolio_history = [self.initial_balance]
        self.position_history = [0.0]
        self.action_history = []
        self.reward_history = []
        self.trade_count = 0
        self._log_count = 0  # for first-10 step logging

        return self._get_observation(), {}

    def _get_observation(self):
        """Build observation: market features + portfolio state."""
        row = self.df.iloc[self.current_step]
        market_obs = row[self.feature_cols].values.astype(np.float32)

        # Rolling vol of asset returns (for observation)
        if len(self.asset_returns_history) >= 3:
            rolling_vol = float(np.std(list(self.asset_returns_history)))
        else:
            rolling_vol = 0.01

        # Drawdown
        dd = (self.peak_value - self.portfolio_value) / (self.peak_value + 1e-8)

        # Portfolio state (4 features)
        portfolio_state = np.array([
            self.current_position,                              # {-1, 0, +1}
            min(self.bars_in_position / 24.0, 1.0),           # normalized hold time
            dd,                                                 # current drawdown
            rolling_vol * 100,                                  # scaled volatility
        ], dtype=np.float32)

        obs = np.concatenate([market_obs, portfolio_state])
        obs = np.nan_to_num(obs, nan=0.0, posinf=5.0, neginf=-5.0)
        return obs.astype(np.float32)

    def step(self, action):
        """
        Execute one step.

        Portfolio update:
            V_t = V_{t-1} * (1 + a_{t-1} * r_t - cost_t)
            cost_t = |a_t - a_{t-1}| * cost_rate

        Reward:
            raw_strategy_return = a_{t-1} * r_t - cost_t
            reward = raw_strategy_return / rolling_std(r_t, 50)
            reward = clip(reward, -5, 5)
        """
        # Decode action
        if isinstance(action, (np.ndarray, list)):
            action_idx = int(action[0]) if hasattr(action, '__len__') else int(action)
        else:
            action_idx = int(action)
        action_idx = max(0, min(2, action_idx))  # clamp to valid range

        target_position = self.ACTION_MAP[action_idx]

        # ── SURVIVAL CONSTRAINT (Step 6) ────────────────────────
        # If portfolio has drawn down > (1 - survival_threshold) of peak,
        # force position to flat to prevent total capital destruction.
        if self.portfolio_value < self.survival_threshold * self.peak_value:
            if not self.survival_mode:
                self.survival_mode = True
            target_position = 0.0  # force flat
        else:
            self.survival_mode = False

        # Enforce minimum holding period
        if (target_position != self.current_position
                and self.bars_in_position < self.min_holding_bars
                and self.bars_in_position > 0):
            # Can't change yet -- force hold
            target_position = self.current_position

        # Record previous position for cost computation
        self.prev_position = self.current_position
        position_change = abs(target_position - self.current_position)

        # Update position
        self.current_position = target_position

        # Track holding
        if target_position == self.prev_position:
            self.bars_in_position += 1
        else:
            self.bars_in_position = 1
            self.trade_count += 1

        # Step forward
        self.current_step += 1
        terminated = self.current_step >= len(self.df) - 1

        # Asset return this bar
        r_t = self.asset_returns[self.current_step] if not terminated else 0.0

        # Transaction cost (only on position changes)
        cost_t = position_change * self.cost_rate

        # ── EXACT multiplicative portfolio update ───────────────
        # V_t = V_{t-1} * (1 + a_{t-1} * r_t - cost_t)
        growth = 1.0 + self.prev_position * r_t - cost_t

        # Portfolio must NEVER go negative
        if growth <= 0:
            raise ValueError(
                f"PORTFOLIO WENT NEGATIVE at step {self.current_step}: "
                f"V={self.portfolio_value:.4f}, a_prev={self.prev_position}, "
                f"r_t={r_t:.6f}, cost={cost_t:.6f}, growth={growth:.6f}"
            )

        self.portfolio_value = self.portfolio_value * growth

        # Update peak for drawdown
        if self.portfolio_value > self.peak_value:
            self.peak_value = self.portfolio_value
        current_dd = (self.peak_value - self.portfolio_value) / (self.peak_value + 1e-8)

        # Track asset return for rolling vol
        self.asset_returns_history.append(r_t)

        # Rolling std of ASSET returns (not portfolio returns)
        if len(self.asset_returns_history) >= 3:
            rolling_vol = float(np.std(list(self.asset_returns_history)))
        else:
            rolling_vol = 0.01
        rolling_vol = max(rolling_vol, 0.0001)  # floor to prevent division explosion

        # ── REWARD: raw strategy return / rolling_vol, clipped ──
        raw_strategy_return = self.prev_position * r_t - cost_t
        reward = raw_strategy_return / rolling_vol
        reward = float(np.clip(reward, -self.reward_clip, self.reward_clip))

        # Activity bonus (exploration mode: reward taking positions)
        if self.activity_bonus > 0:
            reward += self.activity_bonus * abs(self.current_position)

        # Soft survival penalty
        if self.survival_mode:
            reward += self.survival_penalty
            reward = float(np.clip(reward, -self.reward_clip, self.reward_clip))

        # ── Log first 10 steps (debugging) ──────────────────────
        if self._log_count < 10:
            self._log_count += 1
            # Logging is available but suppressed during training.
            # Uncomment for debugging:
            # print(f"  step {self.current_step}: V={self.portfolio_value:.4f} "
            #       f"a_prev={self.prev_position:+.0f} r_t={r_t:+.6f} "
            #       f"cost={cost_t:.6f} growth={growth:.6f} reward={reward:.4f}")

        # ── Record history ──────────────────────────────────────
        self.portfolio_history.append(self.portfolio_value)
        self.position_history.append(self.current_position)
        self.action_history.append(action_idx)
        self.reward_history.append(reward)

        info = {
            'portfolio_value': self.portfolio_value,
            'position': self.current_position,
            'drawdown': current_dd,
            'rolling_vol': rolling_vol,
            'asset_return': r_t,
            'raw_strategy_return': raw_strategy_return,
            'cost': cost_t,
            'survival_mode': self.survival_mode,
        }

        obs = self._get_observation() if not terminated else np.zeros(self.obs_dim, dtype=np.float32)
        return obs, reward, terminated, False, info

    def get_diagnostics(self) -> Dict:
        """Episode diagnostics: Sharpe, Sortino, Calmar, trade stats."""
        port_vals = np.array(self.portfolio_history)
        positions = np.array(self.position_history)
        actions = np.array(self.action_history) if self.action_history else np.array([1])

        # Returns
        rets = np.diff(port_vals) / (port_vals[:-1] + 1e-8) if len(port_vals) > 1 else np.array([0.0])
        mean_ret = np.mean(rets)
        std_ret = np.std(rets) + 1e-9

        # Annualization (hourly bars)
        ann = np.sqrt(24 * 365)

        # Sharpe
        sharpe = (mean_ret / std_ret) * ann

        # Sortino
        neg_rets = rets[rets < 0]
        sortino_denom = np.std(neg_rets) + 1e-9 if len(neg_rets) > 0 else 1e-9
        sortino = (mean_ret / sortino_denom) * ann

        # Calmar
        total_return = (self.portfolio_value / self.initial_balance) - 1
        max_dd = (self.peak_value - np.min(port_vals)) / (self.peak_value + 1e-8)
        calmar = total_return / (max_dd + 1e-9)

        # Trade stats
        n_steps = len(rets)
        n_days = max(n_steps / 24.0, 1.0)
        trades_per_day = self.trade_count / n_days

        # Average holding period (in bars)
        if self.trade_count > 0:
            avg_holding = n_steps / self.trade_count
        else:
            avg_holding = n_steps

        # Exposure
        abs_positions = np.abs(positions)
        avg_exposure = float(np.mean(abs_positions))
        pct_flat = float(np.mean(abs_positions < 0.01)) * 100

        # Action distribution
        action_counts = [0, 0, 0]
        for a in actions:
            action_counts[int(a)] += 1
        total_a = max(sum(action_counts), 1)
        action_dist = [c / total_a for c in action_counts]

        return {
            'final_value': self.portfolio_value,
            'total_return': total_return,
            'max_drawdown': max_dd,
            'sharpe': sharpe,
            'sortino': sortino,
            'calmar': calmar,
            'trade_count': self.trade_count,
            'trades_per_day': trades_per_day,
            'avg_holding_bars': avg_holding,
            'avg_exposure': avg_exposure,
            'pct_flat': pct_flat,
            'action_dist': action_dist,  # [short%, flat%, long%]
            'action_mean': float(np.mean(actions)),
            'action_std': float(np.std(actions)),
            'n_steps': n_steps,
        }


# =====================================================================
#  ACTOR-CRITIC NETWORK — Discrete Actions (Categorical)
# =====================================================================

class ActorCritic(nn.Module):
    """
    Simple 2-layer shared + separate heads for discrete {-1, 0, +1}.
    Intentionally NOT deep — edge first, capacity second.
    """

    def __init__(self, state_dim: int, hidden_dim: int = 256, n_actions: int = 3):
        super().__init__()

        # Shared feature extractor (2 layers)
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )

        # Actor: logits for 3 discrete actions
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.Tanh(),
            nn.Linear(64, n_actions),
        )

        # Critic: single state value
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.constant_(module.bias, 0.0)

    def get_dist(self, state):
        """Get Categorical distribution for discrete actions."""
        features = self.shared(state)
        logits = self.actor(features)
        return Categorical(logits=logits)

    def act(self, state):
        """Sample action, return action_idx, log_prob, value."""
        dist = self.get_dist(state)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        features = self.shared(state)
        value = self.critic(features)
        return action.detach(), log_prob.detach(), value.detach()

    def evaluate(self, state, action):
        """Evaluate actions for PPO update."""
        dist = self.get_dist(state)
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        features = self.shared(state)
        value = self.critic(features)
        return log_prob, value.squeeze(-1), entropy


# =====================================================================
#  ROLLOUT BUFFER
# =====================================================================

class RolloutBuffer:
    """Stores transitions for PPO training."""

    def __init__(self):
        self.states = []
        self.actions = []
        self.logprobs = []
        self.rewards = []
        self.is_terminals = []
        self.values = []

    def add(self, state, action, logprob, reward, done, value):
        self.states.append(state)
        self.actions.append(action)
        self.logprobs.append(logprob)
        self.rewards.append(reward)
        self.is_terminals.append(done)
        self.values.append(value)

    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.logprobs.clear()
        self.rewards.clear()
        self.is_terminals.clear()
        self.values.clear()

    def __len__(self):
        return len(self.states)


# =====================================================================
#  PPO AGENT — Discrete, GAE, Minibatch, Reward Normalization
# =====================================================================

class PPOAgent:
    """
    PPO with:
    - Discrete actions (Categorical)
    - GAE (lambda=0.95)
    - Advantage normalization
    - Reward normalization (running stats)
    - Gradient clipping
    - Entropy bonus (0.005 — lower to reduce random exploration)
    - Minibatch training
    """

    def __init__(
        self,
        state_dim: int,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        eps_clip: float = 0.2,
        K_epochs: int = 10,
        entropy_coef: float = 0.005,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        hidden_dim: int = 256,
        minibatch_size: int = 256,
    ):
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.entropy_coef = entropy_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.minibatch_size = minibatch_size

        self.policy = ActorCritic(state_dim, hidden_dim)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr, eps=1e-5)

        self.policy_old = ActorCritic(state_dim, hidden_dim)
        self.policy_old.load_state_dict(self.policy.state_dict())

        # Running reward normalization (Welford's algorithm)
        self.reward_running_mean = 0.0
        self.reward_running_var = 1.0
        self.reward_count = 0

    def _update_reward_stats(self, rewards):
        """Update running reward statistics."""
        batch_count = len(rewards)
        if batch_count == 0:
            return
        batch_mean = np.mean(rewards)
        batch_var = np.var(rewards)

        total = self.reward_count + batch_count
        delta = batch_mean - self.reward_running_mean
        self.reward_running_mean += delta * batch_count / max(total, 1)
        m_a = self.reward_running_var * self.reward_count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + delta**2 * self.reward_count * batch_count / max(total, 1)
        self.reward_running_var = M2 / max(total, 1)
        self.reward_count = total

    def _normalize_rewards(self, rewards):
        """Normalize rewards using running mean/std."""
        self._update_reward_stats(rewards)
        std = np.sqrt(self.reward_running_var + 1e-8)
        return (np.array(rewards) - self.reward_running_mean) / std

    def _compute_gae(self, rewards, values, dones):
        """Compute Generalized Advantage Estimation."""
        advantages = np.zeros_like(rewards)
        last_gae = 0.0

        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0.0
            else:
                next_value = values[t + 1]

            if dones[t]:
                next_value = 0.0
                last_gae = 0.0

            delta = rewards[t] + self.gamma * next_value - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * last_gae
            advantages[t] = last_gae

        returns = advantages + values
        return advantages, returns

    def update(self, memory):
        """PPO update with GAE, advantage normalization, minibatch."""
        if len(memory.states) == 0:
            return {}

        # Convert to tensors
        raw_rewards = np.array(memory.rewards)
        normalized_rewards = self._normalize_rewards(raw_rewards)

        old_states = torch.stack(memory.states).detach()
        old_actions = torch.stack(memory.actions).detach()
        old_logprobs = torch.stack(memory.logprobs).detach()
        dones = np.array(memory.is_terminals, dtype=np.float32)

        # Value estimates for GAE
        with torch.no_grad():
            _, old_values, _ = self.policy_old.evaluate(old_states, old_actions)
            old_values_np = old_values.numpy()

        # Compute GAE
        advantages, returns = self._compute_gae(normalized_rewards, old_values_np, dones)
        advantages_t = torch.tensor(advantages, dtype=torch.float32)
        returns_t = torch.tensor(returns, dtype=torch.float32)

        # Normalize advantages
        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

        # Minibatch PPO update
        n = len(old_states)
        total_loss_info = {'policy_loss': 0.0, 'value_loss': 0.0, 'entropy': 0.0}
        n_updates = 0

        for _ in range(self.K_epochs):
            indices = np.random.permutation(n)

            for start in range(0, n, self.minibatch_size):
                end = start + self.minibatch_size
                mb_idx = indices[start:end]
                if len(mb_idx) < 2:
                    continue

                mb_states = old_states[mb_idx]
                mb_actions = old_actions[mb_idx]
                mb_old_logprobs = old_logprobs[mb_idx]
                mb_advantages = advantages_t[mb_idx]
                mb_returns = returns_t[mb_idx]

                logprobs, state_values, dist_entropy = self.policy.evaluate(
                    mb_states, mb_actions
                )

                # PPO clipped ratio
                ratios = torch.exp(logprobs - mb_old_logprobs)
                surr1 = ratios * mb_advantages
                surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * mb_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                value_loss = self.vf_coef * nn.functional.mse_loss(state_values, mb_returns)

                # Entropy bonus (lower = less random)
                entropy_loss = -self.entropy_coef * dist_entropy.mean()

                loss = policy_loss + value_loss + entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                total_loss_info['policy_loss'] += policy_loss.item()
                total_loss_info['value_loss'] += value_loss.item()
                total_loss_info['entropy'] += dist_entropy.mean().item()
                n_updates += 1

        # Sync old policy
        self.policy_old.load_state_dict(self.policy.state_dict())

        if n_updates > 0:
            for k in total_loss_info:
                total_loss_info[k] /= n_updates

        return total_loss_info
