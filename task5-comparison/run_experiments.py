"""
run_experiments.py - Task 5 / Experiments B: effect of `decay` and `eps_min`
=============================================================================
Trains every configuration with the shared `train()` function of Task 3
(task3-qlearning/qagent.py, not modified) and saves the raw results:

    results/runs.npz            learning curves, Q-tables and greedy scores
    results/runs.csv            one line per (configuration, seed)

Usage:  python run_experiments.py              (9 runs of 1 to 5 min each)
        python run_experiments.py --workers 4  (runs in parallel)
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "task3-qlearning"))
from qagent import evaluate_greedy, train  # noqa: E402

RESULTS = HERE / "results"

# Only `decay` or `eps_min` changes from one configuration to the next.
CONFIGS = {
    "base":     {"decay": 100, "eps_min": 0.01},
    "decay10":  {"decay": 10,  "eps_min": 0.01},
    "epsmin01": {"decay": 100, "eps_min": 0.1},
}
SEEDS = [42, 123, 7]
N_EPISODES = 20_000
N_EVAL = 500
BINS = (12, 12)
ALPHA, GAMMA = 0.008, 0.99


def run_one(job):
    """Train and evaluate one (configuration, seed) pair."""
    name, seed = job
    env = gym.make("MountainCar-v0")
    start = time.process_time()          # CPU time: not disturbed by parallel runs
    Q, rewards = train(env, n_episodes=N_EPISODES, alpha=ALPHA, gamma=GAMMA,
                       eps_start=1.0, eps_decay=1.0,   # both ignored by "log"
                       bins=BINS, seed=seed, schedule="log", **CONFIGS[name])
    minutes = (time.process_time() - start) / 60
    # Same evaluation protocol as Task 3: 500 greedy episodes, seed 1000 + seed
    scores = evaluate_greedy(env, Q, bins=BINS, n=N_EVAL, seed=1000 + seed)
    env.close()
    print(f"{name:9s} seed {seed:4d}  greedy {np.mean(scores):8.2f}  "
          f"last-100 {np.mean(rewards[-100:]):8.2f}  {minutes:.1f} min", flush=True)
    return name, seed, Q, np.array(rewards), np.array(scores), minutes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    workers = parser.parse_args().workers

    jobs = [(name, seed) for seed in SEEDS for name in CONFIGS]
    with ProcessPoolExecutor(workers) as pool:
        runs = list(pool.map(run_one, jobs))

    arrays, rows = {}, []
    for name, seed, Q, rewards, scores, minutes in runs:
        arrays[f"{name}_{seed}_Q"] = Q
        arrays[f"{name}_{seed}_rewards"] = rewards.astype(np.int16)
        arrays[f"{name}_{seed}_scores"] = scores.astype(np.int16)
        rows.append({
            "config": name, "seed": seed, **CONFIGS[name],
            "greedy_mean": round(scores.mean(), 2),
            "greedy_std": round(scores.std(), 2),
            "greedy_best": scores.max(),
            "goal_reached_pct": round(100 * np.mean(scores > -200), 1),
            "train_last100": round(rewards[-100:].mean(), 2),
            "train_mean": round(rewards.mean(), 2),
            "train_steps": int(-rewards.sum()),
            "cpu_minutes": round(minutes, 2),
        })
    RESULTS.mkdir(exist_ok=True)
    np.savez_compressed(RESULTS / "runs.npz", **arrays)
    pd.DataFrame(rows).to_csv(RESULTS / "runs.csv", index=False)


if __name__ == "__main__":
    main()
