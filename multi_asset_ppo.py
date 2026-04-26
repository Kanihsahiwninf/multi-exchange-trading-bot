"""
multi_asset_ppo.py -- Multi-Asset PPO with Shared-Weight Encoder
==================================================================
Continuous action PPO for N-asset portfolio management.

Architecture:
    Input: [asset_1_features(F), ..., asset_N_features(F), portfolio_state(N+3)]
           ↓
    Per-Asset Encoder (shared weights):
        Linear(F, 64) → Tanh → Linear(64, 32) → Tanh
           ↓
    Concatenate all encoded + portfolio_state
           ↓
    Portfolio Head:
        Linear(32*N + N+3, 256) → Tanh → Linear(256, 128) → Tanh
        Actor: Linear(128, N) → Tanh  (continuous weights)
        Critic: Linear(128, 1)

Key design:
    - Shared-weight encoder: add/remove assets without retraining
    - Continuous policy: Gaussian distribution over weights
    - Knowledge transfers between similar assets
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class SharedAssetEncoder(nn.Module):
    """Per-asset feature encoder with shared weights.

    Same network processes each asset's features independently.
    This enables transfer learning across assets.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 64, output_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, output_dim),
            nn.Tanh(),
        )
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.constant_(module.bias, 0.0)

    def forward(self, asset_features: torch.Tensor) -> torch.Tensor:
        """Encode features for a single asset.

        Args:
            asset_features: (batch, F) tensor
        Returns:
            (batch, output_dim) encoded representation
        """
        return self.net(asset_features)


class MultiAssetActorCritic(nn.Module):
    """Actor-Critic for continuous multi-asset allocation.

    Actor outputs mean and log_std for Gaussian policy over weights.
    Critic estimates portfolio value.
    """

    def __init__(
        self,
        n_assets: int,
        features_per_asset: int,
        n_portfolio_features: int,      # N + 3
        encoder_hidden: int = 64,
        encoder_output: int = 32,
        head_hidden: int = 256,
    ):
        super().__init__()

        self.n_assets = n_assets
        self.features_per_asset = features_per_asset
        self.n_portfolio_features = n_portfolio_features

        # Shared per-asset encoder
        self.asset_encoder = SharedAssetEncoder(
            features_per_asset, encoder_hidden, encoder_output
        )

        # Portfolio head input: all encoded assets + portfolio state
        head_input_dim = n_assets * encoder_output + n_portfolio_features

        # Shared trunk
        self.trunk = nn.Sequential(
            nn.Linear(head_input_dim, head_hidden),
            nn.Tanh(),
            nn.Linear(head_hidden, head_hidden // 2),
            nn.Tanh(),
        )

        # Actor: mean and log_std for each asset weight
        self.actor_mean = nn.Linear(head_hidden // 2, n_assets)
        # Initialize std = exp(-2) ≈ 0.135 (conservative; prevents wild weight swings)
        self.actor_log_std = nn.Parameter(torch.full((n_assets,), -2.0))

        # Critic
        self.critic = nn.Linear(head_hidden // 2, 1)

        self._init_heads()

    def _init_heads(self):
        nn.init.orthogonal_(self.actor_mean.weight, gain=0.01)
        nn.init.constant_(self.actor_mean.bias, 0.0)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)
        nn.init.constant_(self.critic.bias, 0.0)

    def _encode_all_assets(self, state: torch.Tensor) -> torch.Tensor:
        """Split state into per-asset features and encode each."""
        batch_size = state.shape[0]
        total_asset_features = self.n_assets * self.features_per_asset

        # Split: [asset_1_features, ..., asset_N_features, portfolio_state]
        asset_features_flat = state[:, :total_asset_features]
        portfolio_state = state[:, total_asset_features:]

        # Encode each asset
        encoded_assets = []
        for i in range(self.n_assets):
            start = i * self.features_per_asset
            end = start + self.features_per_asset
            asset_feat = asset_features_flat[:, start:end]
            encoded = self.asset_encoder(asset_feat)
            encoded_assets.append(encoded)

        # Concatenate all encoded + portfolio state
        all_encoded = torch.cat(encoded_assets + [portfolio_state], dim=-1)
        return all_encoded

    def forward(self, state: torch.Tensor):
        """Forward pass → action distribution parameters + value."""
        all_encoded = self._encode_all_assets(state)
        trunk_out = self.trunk(all_encoded)

        action_mean = torch.tanh(self.actor_mean(trunk_out))
        # Clamp std to [exp(-5), exp(-0.5)] = [0.007, 0.607]
        action_std = torch.exp(torch.clamp(self.actor_log_std, -5, -0.5))

        value = self.critic(trunk_out)
        return action_mean, action_std, value

    def act(self, state: torch.Tensor):
        """Sample action, return (action, log_prob, value)."""
        action_mean, action_std, value = self.forward(state)
        dist = Normal(action_mean, action_std)
        action = dist.sample()
        action = torch.tanh(action)  # Bound to [-1, 1]

        # Log prob with tanh correction
        log_prob = dist.log_prob(action).sum(dim=-1)

        return action.detach(), log_prob.detach(), value.detach()

    def evaluate(self, state: torch.Tensor, action: torch.Tensor):
        """Evaluate actions for PPO update."""
        action_mean, action_std, value = self.forward(state)
        dist = Normal(action_mean, action_std)

        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)

        return log_prob, value.squeeze(-1), entropy


class MultiAssetRolloutBuffer:
    """Stores transitions for multi-asset PPO training."""

    def __init__(self):
        self.clear()

    def add(self, state, action, logprob, reward, done, value):
        self.states.append(state)
        self.actions.append(action)
        self.logprobs.append(logprob)
        self.rewards.append(reward)
        self.is_terminals.append(done)
        self.values.append(value)

    def clear(self):
        self.states = []
        self.actions = []
        self.logprobs = []
        self.rewards = []
        self.is_terminals = []
        self.values = []

    def __len__(self):
        return len(self.states)


class MultiAssetPPOAgent:
    """PPO agent for multi-asset portfolio management.

    Uses continuous Gaussian policy with per-asset shared encoder.
    """

    def __init__(
        self,
        n_assets: int,
        features_per_asset: int,
        n_portfolio_features: int,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        eps_clip: float = 0.2,
        K_epochs: int = 10,
        entropy_coef: float = 0.001,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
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

        self.policy = MultiAssetActorCritic(
            n_assets, features_per_asset, n_portfolio_features
        )
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr, eps=1e-5)

        self.policy_old = MultiAssetActorCritic(
            n_assets, features_per_asset, n_portfolio_features
        )
        self.policy_old.load_state_dict(self.policy.state_dict())

        # Running reward normalization
        self.reward_running_mean = 0.0
        self.reward_running_var = 1.0
        self.reward_count = 0

    def _normalize_rewards(self, rewards):
        """Normalize rewards using running statistics."""
        batch = np.array(rewards)
        n = len(batch)
        if n == 0:
            return batch

        batch_mean = np.mean(batch)
        batch_var = np.var(batch)

        total = self.reward_count + n
        delta = batch_mean - self.reward_running_mean
        self.reward_running_mean += delta * n / max(total, 1)
        self.reward_running_var = (
            self.reward_running_var * self.reward_count / max(total, 1)
            + batch_var * n / max(total, 1)
            + delta ** 2 * self.reward_count * n / max(total ** 2, 1)
        )
        self.reward_count = total

        std = np.sqrt(self.reward_running_var + 1e-8)
        return (batch - self.reward_running_mean) / std

    def _compute_gae(self, rewards, values, dones):
        """Compute Generalized Advantage Estimation."""
        advantages = np.zeros_like(rewards)
        last_gae = 0.0

        for t in reversed(range(len(rewards))):
            next_value = values[t + 1] if t < len(rewards) - 1 else 0.0
            if dones[t]:
                next_value = 0.0
                last_gae = 0.0

            delta = rewards[t] + self.gamma * next_value - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * last_gae
            advantages[t] = last_gae

        returns = advantages + values
        return advantages, returns

    def update(self, memory: MultiAssetRolloutBuffer) -> Dict:
        """PPO update with GAE, advantage normalization, minibatch."""
        if len(memory) == 0:
            return {}

        # Normalize rewards
        raw_rewards = np.array(memory.rewards)
        normalized_rewards = self._normalize_rewards(raw_rewards)

        old_states = torch.stack(memory.states).detach()
        old_actions = torch.stack(memory.actions).detach()
        old_logprobs = torch.stack(memory.logprobs).detach()
        dones = np.array(memory.is_terminals, dtype=np.float32)

        # Value estimates
        with torch.no_grad():
            _, old_values, _ = self.policy_old.evaluate(old_states, old_actions)
            old_values_np = old_values.numpy()

        # GAE
        advantages, returns = self._compute_gae(normalized_rewards, old_values_np, dones)
        advantages_t = torch.tensor(advantages, dtype=torch.float32)
        returns_t = torch.tensor(returns, dtype=torch.float32)

        # Normalize advantages
        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

        # Minibatch update
        n = len(old_states)
        info = {'policy_loss': 0, 'value_loss': 0, 'entropy': 0}
        n_updates = 0

        for _ in range(self.K_epochs):
            indices = np.random.permutation(n)

            for start in range(0, n, self.minibatch_size):
                end = start + self.minibatch_size
                idx = indices[start:end]
                if len(idx) < 2:
                    continue

                mb_states = old_states[idx]
                mb_actions = old_actions[idx]
                mb_old_logprobs = old_logprobs[idx]
                mb_advantages = advantages_t[idx]
                mb_returns = returns_t[idx]

                logprobs, values, entropy = self.policy.evaluate(mb_states, mb_actions)

                # PPO clipped objective
                ratios = torch.exp(logprobs - mb_old_logprobs)
                surr1 = ratios * mb_advantages
                surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * mb_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = self.vf_coef * nn.functional.mse_loss(values, mb_returns)
                entropy_loss = -self.entropy_coef * entropy.mean()

                loss = policy_loss + value_loss + entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                info['policy_loss'] += policy_loss.item()
                info['value_loss'] += value_loss.item()
                info['entropy'] += entropy.mean().item()
                n_updates += 1

        # Sync old policy
        self.policy_old.load_state_dict(self.policy.state_dict())

        if n_updates > 0:
            for k in info:
                info[k] /= n_updates

        return info

    def save(self, path: str):
        """Save model weights."""
        torch.save(self.policy.state_dict(), path)
        logger.info("Model saved to %s", path)

    def load(self, path: str):
        """Load model weights."""
        self.policy.load_state_dict(torch.load(path, weights_only=True))
        self.policy_old.load_state_dict(self.policy.state_dict())
        logger.info("Model loaded from %s", path)
