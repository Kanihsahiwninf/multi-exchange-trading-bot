"""
tests/test_environment.py -- Portfolio Dynamics Unit Tests (v4)
===============================================================
Validates the fundamental invariants of the audited trading environment:

1. a=0 for all t -> V_t constant (no transaction costs when flat)
2. a=1 for all t -> V_T approximates buy & hold (net of costs)
3. a=-1 for all t -> V_T approximates inverse buy & hold (net of costs)
4. Rewards are bounded within [-5, 5]
5. Portfolio value never goes negative
6. Survival constraint fires when drawdown > 80%
7. Reward magnitude is sane (mean |reward| < 2.0)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from rl_agent import TradingEnv


def make_synthetic_data(n=200, seed=42):
    """Create synthetic OHLCV with known price path."""
    np.random.seed(seed)
    returns = np.random.randn(n) * 0.005  # 0.5% hourly vol
    prices = 30000 * np.exp(np.cumsum(returns))
    df = pd.DataFrame({
        'open': prices * 0.999,
        'high': prices * 1.002,
        'low': prices * 0.998,
        'close': prices,
        'volume': np.random.exponential(500, n),
    })
    return df, returns


def make_crashing_data(n=200):
    """Create data with a severe crash to test survival constraint."""
    prices = np.ones(n) * 30000
    # Steep decline of 5% per bar for 50 bars (drives V below 0.2*peak)
    for i in range(1, 51):
        prices[i] = prices[i-1] * 0.95
    # Stable afterward
    for i in range(51, n):
        prices[i] = prices[50]
    df = pd.DataFrame({
        'open': prices * 0.999,
        'high': prices * 1.002,
        'low': prices * 0.998,
        'close': prices,
        'volume': np.ones(n) * 500,
    })
    return df, prices


def test_flat_position_preserves_value():
    """
    TEST 1: If action = 0 (flat) for all steps, portfolio value must stay constant.
    No transaction costs should be incurred.
    """
    df, _ = make_synthetic_data()
    df['dummy_z'] = 0.0

    env = TradingEnv(df, initial_balance=10000.0)
    state, _ = env.reset()

    initial_value = env.portfolio_value
    done = False
    while not done:
        # Action 1 = flat (index 1 maps to position 0)
        state, reward, terminated, truncated, info = env.step(1)
        done = terminated or truncated

    final_value = env.portfolio_value

    diff = abs(final_value - initial_value)
    print(f"  TEST 1: Flat position")
    print(f"    Initial: ${initial_value:.2f}  Final: ${final_value:.2f}  Diff: ${diff:.6f}")
    assert diff < 0.01, f"FAIL: Flat portfolio changed by ${diff:.2f}"
    print(f"    PASS")


def test_long_equals_buy_and_hold():
    """
    TEST 2: If action = +1 (long) for all steps, portfolio should approximate
    buy-and-hold, minus the initial entry transaction cost.
    """
    df, _ = make_synthetic_data()
    df['dummy_z'] = 0.0

    cost_rate = 0.0025
    env = TradingEnv(df, initial_balance=10000.0, cost_rate=cost_rate)
    state, _ = env.reset()

    done = False
    while not done:
        # Action 2 = long (index 2 maps to position +1)
        state, reward, terminated, truncated, info = env.step(2)
        done = terminated or truncated

    agent_value = env.portfolio_value

    # Buy and hold: just the price appreciation
    prices = df['close'].values
    bh_return = prices[-1] / prices[0] - 1
    bh_value = 10000.0 * (1 + bh_return)

    # Agent should be close to B&H, just minus the initial entry cost
    entry_cost = 10000.0 * cost_rate
    expected_min = bh_value - entry_cost * 2  # some tolerance

    diff_pct = abs(agent_value - bh_value) / bh_value * 100

    print(f"  TEST 2: Long = Buy & Hold")
    print(f"    Agent: ${agent_value:.2f}  B&H: ${bh_value:.2f}  Diff: {diff_pct:.2f}%")
    assert diff_pct < 2.0, f"FAIL: Long position differs from B&H by {diff_pct:.2f}%"
    print(f"    PASS")


def test_short_equals_inverse():
    """
    TEST 3: If action = -1 (short) for all steps, portfolio should approximate
    inverse buy-and-hold, minus transaction costs.
    """
    df, _ = make_synthetic_data()
    df['dummy_z'] = 0.0

    env = TradingEnv(df, initial_balance=10000.0, cost_rate=0.0025)
    state, _ = env.reset()

    done = False
    while not done:
        # Action 0 = short (index 0 maps to position -1)
        state, reward, terminated, truncated, info = env.step(0)
        done = terminated or truncated

    agent_value = env.portfolio_value

    # Inverse buy and hold: price goes up -> you lose, price goes down -> you gain
    prices = df['close'].values
    cumulative = 1.0
    for i in range(1, len(prices)):
        r = prices[i] / prices[i - 1] - 1
        cumulative *= (1 - r)  # inverse return
    inverse_bh_value = 10000.0 * cumulative

    diff_pct = abs(agent_value - inverse_bh_value) / max(inverse_bh_value, 1) * 100

    print(f"  TEST 3: Short = Inverse B&H")
    print(f"    Agent: ${agent_value:.2f}  Inverse B&H: ${inverse_bh_value:.2f}  Diff: {diff_pct:.2f}%")
    assert diff_pct < 2.0, f"FAIL: Short position differs from inverse B&H by {diff_pct:.2f}%"
    print(f"    PASS")


def test_reward_is_bounded():
    """
    TEST 4: All rewards must be within [-5, 5] clip range.
    """
    df, _ = make_synthetic_data()
    df['dummy_z'] = 0.0

    env = TradingEnv(df, initial_balance=10000.0)
    state, _ = env.reset()

    rewards = []
    done = False
    actions = [0, 1, 2]  # cycle through all actions
    step = 0
    while not done:
        action = actions[step % 3]
        state, reward, terminated, truncated, info = env.step(action)
        rewards.append(reward)
        done = terminated or truncated
        step += 1

    rewards = np.array(rewards)
    max_r = np.max(np.abs(rewards))
    print(f"  TEST 4: Reward bounded")
    print(f"    Max |reward|: {max_r:.4f}  (limit: 5.0)")
    assert max_r <= 5.0 + 1e-6, f"FAIL: Reward {max_r} exceeds clip bound"
    print(f"    PASS")


def test_portfolio_never_negative():
    """
    TEST 5: Portfolio value must always be positive.
    """
    df, _ = make_synthetic_data(n=500)
    df['dummy_z'] = 0.0

    env = TradingEnv(df, initial_balance=10000.0)
    state, _ = env.reset()

    done = False
    step = 0
    while not done:
        # Random actions
        action = np.random.randint(0, 3)
        state, reward, terminated, truncated, info = env.step(action)
        assert env.portfolio_value > 0, f"FAIL: Portfolio went to {env.portfolio_value} at step {step}"
        done = terminated or truncated
        step += 1

    print(f"  TEST 5: Portfolio never negative")
    print(f"    Min portfolio value: ${min(env.portfolio_history):.2f}")
    print(f"    PASS")


def test_survival_constraint():
    """
    TEST 6: When portfolio drops below 20% of peak, all positions should be forced flat.
    """
    df, prices = make_crashing_data(n=200)
    df['dummy_z'] = 0.0

    env = TradingEnv(df, initial_balance=10000.0, survival_threshold=0.2)
    state, _ = env.reset()

    done = False
    survival_triggered = False
    while not done:
        # Always try to go long (into the crash)
        state, reward, terminated, truncated, info = env.step(2)
        if info.get('survival_mode', False):
            survival_triggered = True
            # When survival mode is active, position should be flat
            assert env.current_position == 0.0, \
                f"FAIL: Survival mode active but position = {env.current_position}"
        done = terminated or truncated

    print(f"  TEST 6: Survival constraint")
    print(f"    Survival triggered: {survival_triggered}")
    print(f"    Final portfolio: ${env.portfolio_value:.2f}")
    assert survival_triggered, "FAIL: Survival constraint never triggered during crash"
    assert env.portfolio_value > 0, "FAIL: Portfolio went to zero"
    print(f"    PASS")


def test_reward_magnitude_sane():
    """
    TEST 7: Average |reward| should be reasonable (< 2.0) over a full episode.
    """
    df, _ = make_synthetic_data(n=500)
    df['dummy_z'] = 0.0

    env = TradingEnv(df, initial_balance=10000.0)
    state, _ = env.reset()

    rewards = []
    done = False
    while not done:
        # Use long position (constant, no cost after entry)
        state, reward, terminated, truncated, info = env.step(2)
        rewards.append(reward)
        done = terminated or truncated

    mean_abs = np.mean(np.abs(rewards))
    print(f"  TEST 7: Reward magnitude (long-only)")
    print(f"    Mean |reward|: {mean_abs:.4f}")
    assert mean_abs < 2.0, f"FAIL: Mean |reward| = {mean_abs:.4f} is too large"
    print(f"    PASS")


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("  ENVIRONMENT UNIT TESTS (v4)")
    print("=" * 60)

    test_flat_position_preserves_value()
    test_long_equals_buy_and_hold()
    test_short_equals_inverse()
    test_reward_is_bounded()
    test_portfolio_never_negative()
    test_survival_constraint()
    test_reward_magnitude_sane()

    print("\n  ALL 7 TESTS PASSED")
    print("=" * 60 + "\n")
