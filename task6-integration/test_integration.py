"""Integration checks: run `pytest` from the repository root."""
import importlib.util
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "task3-qlearning"))
import qagent  # noqa: E402


def load(path):
    """Import a module from its path (the folder names contain hyphens)."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_task2_and_task3_discretizers_agree():
    task2 = load(ROOT / "task2-discretization" / "discretization.py")
    env = gym.make("MountainCar-v0")
    low, high = env.observation_space.low, env.observation_space.high
    points = np.random.default_rng(0).uniform(low, high, size=(20_000, 2))
    points = np.vstack([points, low, high]).astype(np.float32)
    for n in (8, 12, 20):
        d2 = task2.make_discretizer(n, low, high)
        d3 = qagent.make_discretizer(low, high, (n, n))
        assert all(d2(p) == d3(p) for p in points)


def test_update_rule_on_a_hand_computed_example():
    Q = np.zeros((12, 12, 3))
    Q[5, 6, 2], Q[5, 7] = -5, [-4, -6, -7]
    # target = -1 + 0.99 * (-4) = -4.96  ->  -5 + 0.1 * (-4.96 + 5) = -4.996
    qagent.q_learning_update(Q, (5, 6), 2, -1, (5, 7), 0.1, 0.99, terminated=False)
    assert np.isclose(Q[5, 6, 2], -4.996)
    # Flag reached: no future value, target = -1
    qagent.q_learning_update(Q, (5, 6), 0, -1, (5, 7), 0.1, 0.99, terminated=True)
    assert np.isclose(Q[5, 6, 0], -0.1)


def test_log_schedule():
    assert qagent.log_schedule(0, 0.01, 100) == 1.0
    assert qagent.log_schedule(99, 0.01, 100) == 1.0
    assert np.isclose(qagent.log_schedule(500, 0.01, 100), 0.3002, atol=1e-4)
    assert qagent.log_schedule(5000, 0.01, 100) == 0.01


def test_training_is_reproducible():
    def run():
        env = gym.make("MountainCar-v0")
        return qagent.train(env, n_episodes=30, alpha=0.008, gamma=0.99, eps_start=1.0,
                            eps_min=0.01, eps_decay=0.9999, bins=(12, 12), seed=42,
                            schedule="log", decay=10)
    (q1, r1), (q2, r2) = run(), run()
    assert np.array_equal(q1, q2) and r1 == r2
