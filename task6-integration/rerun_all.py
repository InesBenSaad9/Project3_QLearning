"""
rerun_all.py - Task 6: final full rerun of every experiment of the project
==========================================================================
Trains every configuration used in the report with the shared Task 3 module
(task3-qlearning/qagent.py, not modified), always with the same protocol:
greedy evaluation (epsilon = 0) over 500 episodes, reset seeds 1000 + seed.

    results/rerun.csv    one line per (configuration, seed)
    results/rerun.npz    training rewards, greedy scores and Q-tables

Usage:  python task6-integration/rerun_all.py --workers 2     (about 30 min)
Then :  python task6-integration/check_results.py
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "task3-qlearning"))
from qagent import evaluate_greedy, train  # noqa: E402

RESULTS = HERE / "results"
SEEDS3 = (42, 123, 7)
SEEDS5 = (42, 123, 2024, 7, 99)

# Reference configuration; every experiment changes only the values listed below.
REFERENCE = {"alpha": 0.008, "gamma": 0.99, "eps_min": 0.01, "decay": 100,
             "bins": 12, "schedule": "log", "episodes": 20_000}

EXPERIMENTS = {
    # name: (changes to the reference, seeds, task that owns the experiment)
    "reference":      ({}, SEEDS5, "3"),
    "exponential":    ({"schedule": "exponential"}, SEEDS5, "3"),
    "extended_100k":  ({"episodes": 100_000}, SEEDS3, "3"),
    "bins_8":         ({"bins": 8}, SEEDS3, "2"),
    "bins_20":        ({"bins": 20}, SEEDS3, "2"),
    "alpha_0.05":     ({"alpha": 0.05}, SEEDS3, "4"),
    "gamma_0.55":     ({"gamma": 0.55}, SEEDS3, "4"),
    "alpha_0.05_gamma_0.55": ({"alpha": 0.05, "gamma": 0.55}, SEEDS3, "4"),
    "decay_10":       ({"decay": 10}, SEEDS3, "5"),
    "eps_min_0.1":    ({"eps_min": 0.1}, SEEDS3, "5"),
}


def run_one(name, seed):
    """Train and evaluate one (experiment, seed) pair."""
    changes, _, task = EXPERIMENTS[name]
    cfg = {**REFERENCE, **changes}
    bins = (cfg["bins"], cfg["bins"])
    env = gym.make("MountainCar-v0")
    Q, rewards = train(env, n_episodes=cfg["episodes"], alpha=cfg["alpha"],
                       gamma=cfg["gamma"], eps_start=1.0, eps_min=cfg["eps_min"],
                       eps_decay=0.9999, bins=bins, seed=seed,
                       schedule=cfg["schedule"], decay=cfg["decay"])
    scores = np.array(evaluate_greedy(env, Q, bins=bins, n=500, seed=1000 + seed))
    env.close()
    row = {"experiment": name, "task": task, "seed": seed, **cfg,
           "greedy_mean": round(scores.mean(), 2),
           "greedy_std": round(scores.std(), 2),
           "goal_reached_pct": round(100 * np.mean(scores > -200), 1),
           "train_last100": round(np.mean(rewards[-100:]), 2)}
    return row, np.array(rewards, dtype=np.int16), scores.astype(np.int16), Q


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    workers = parser.parse_args().workers

    jobs = [(name, seed) for name, (_, seeds, _) in EXPERIMENTS.items() for seed in seeds]
    jobs.sort(key=lambda j: j[0] != "extended_100k")      # longest runs first
    rows, arrays = [], {}
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(run_one, *job): job for job in jobs}
        for done, future in enumerate(as_completed(futures), 1):
            name, seed = futures[future]
            row, rewards, scores, Q = future.result()
            rows.append(row)
            arrays[f"{name}|{seed}|rewards"] = rewards
            arrays[f"{name}|{seed}|scores"] = scores
            arrays[f"{name}|{seed}|Q"] = Q
            print(f"[{done}/{len(jobs)}] {name} seed {seed}: "
                  f"greedy {row['greedy_mean']}", flush=True)

    order = {name: i for i, name in enumerate(EXPERIMENTS)}
    rows.sort(key=lambda r: (order[r["experiment"]], SEEDS5.index(r["seed"])))
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / "rerun.csv", index=False)
    np.savez_compressed(RESULTS / "rerun.npz", **arrays)


if __name__ == "__main__":
    main()
