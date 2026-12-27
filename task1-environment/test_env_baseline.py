"""Checks of Task 1: run `pytest` from the repository root or from this folder."""
import numpy as np
import pytest

import env_baseline as eb


@pytest.fixture
def env():
    env = eb.make_env()
    yield env
    env.close()


def test_environment_facts(env):
    facts = eb.describe_env(env)
    assert (facts["position_min"], facts["position_max"]) == (-1.2, 0.6)
    assert facts["velocity_max"] == 0.07 and facts["n_actions"] == 3
    assert facts["goal_position"] == 0.5
    assert facts["max_episode_steps"] == 200 and facts["reward_threshold"] == -110


def test_start_state(env):
    starts = np.array([env.reset(seed=s)[0] for s in range(500)])
    assert starts[:, 0].min() >= -0.6 and starts[:, 0].max() <= -0.4
    assert np.all(starts[:, 1] == 0)


def test_physics_copy_matches_gymnasium(env):
    rng = np.random.default_rng(0)
    for policy in eb.POLICIES.values():
        env.reset(seed=3)
        position, velocity = env.unwrapped.state
        obs, done = np.array([position, velocity]), False
        while not done:
            action = policy(obs, rng)
            obs, _, terminated, truncated, _ = env.step(action)
            position, velocity = eb.physics_step(position, velocity, action)
            assert np.allclose(env.unwrapped.state, (position, velocity), atol=1e-12)
            done = terminated or truncated


def test_random_agent_fails_and_is_reproducible(env):
    a = eb.evaluate_policy(env, eb.random_policy, n=20, seed=1042)
    b = eb.evaluate_policy(env, eb.random_policy, n=20, seed=1042)
    assert a.equals(b)
    assert (a.reward == -200).all() and not a.success.any()


def test_momentum_policy_reaches_the_flag(env):
    df = eb.evaluate_policy(env, eb.momentum_policy, n=20, seed=1042)
    assert df.success.all() and (df.max_position >= 0.5).all()
    assert (df.reward == -df.steps).all()
