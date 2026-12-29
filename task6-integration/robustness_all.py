"""
robustness_all.py - Task 6: the comparisons of Tasks 2, 3 and 4 on 200 seeds
============================================================================
Three seeds are too few to rank configurations (Task 5 showed it for epsilon and
decay). This script extends the 200-seed check of task5-comparison/robustness_check.py
to the grid size, alpha, gamma and the number of episodes, with the same compiled
(numba) copy of the environment and of the Task 3 algorithm. The random numbers
differ from Gymnasium, so only the averages are comparable.

Usage:  python task6-integration/robustness_all.py     (a few minutes)
Output: results/robustness_all.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange

RESULTS = Path(__file__).resolve().parent / "results"
N_SEEDS, N_EVAL, MAX_STEPS = 200, 500, 200
EPS_MIN, DECAY = 0.01, 100.0


@njit
def log_schedule(t, minimum, decay):
    return max(minimum, min(1.0, 1.0 - np.log10((t + 1) / decay)))


@njit
def bucket(x, low, high, bins):
    return min(bins - 1, max(0, int((x - low) / (high - low) * bins)))


@njit
def episode(Q, epsilon, alpha, gamma):
    """Play one episode; learns only if alpha > 0. Returns the total reward."""
    bins = Q.shape[0]
    pos, vel = np.random.uniform(-0.6, -0.4), 0.0
    i, j = bucket(pos, -1.2, 0.6, bins), bucket(vel, -0.07, 0.07, bins)
    for step in range(1, MAX_STEPS + 1):
        if np.random.random() < epsilon:
            action = np.random.randint(0, 3)
        else:                                       # greedy, random tie-break
            best, action, ties = Q[i, j].max(), 0, 0
            for a in range(3):
                if Q[i, j, a] == best:
                    ties += 1
                    if np.random.random() * ties < 1.0:
                        action = a
        # MountainCar-v0 dynamics (Gymnasium source)
        vel += (action - 1) * 0.001 - np.cos(3 * pos) * 0.0025
        vel = min(0.07, max(-0.07, vel))
        pos = min(0.6, max(-1.2, pos + vel))
        if pos == -1.2 and vel < 0:
            vel = 0.0
        done = pos >= 0.5 and vel >= 0
        ni, nj = bucket(pos, -1.2, 0.6, bins), bucket(vel, -0.07, 0.07, bins)
        if alpha > 0:
            target = -1.0 if done else -1.0 + gamma * Q[ni, nj].max()
            Q[i, j, action] += alpha * (target - Q[i, j, action])
        i, j = ni, nj
        if done:
            break
    return -step


@njit(parallel=True)
def greedy_scores(bins, alpha_min, gamma, n_episodes):
    """Mean greedy score of each independently trained agent."""
    out = np.empty(N_SEEDS)
    for k in prange(N_SEEDS):
        np.random.seed(k)
        Q = np.zeros((bins, bins, 3))
        for t in range(n_episodes):
            episode(Q, log_schedule(t, EPS_MIN, DECAY),
                    log_schedule(t, alpha_min, DECAY), gamma)
        total = 0
        for _ in range(N_EVAL):
            total += episode(Q, 0.0, 0.0, gamma)
        out[k] = total / N_EVAL
    return out


CASES = {
    # name: (bins, alpha, gamma, episodes)
    "reference":             (12, 0.008, 0.99, 20_000),
    "bins_8":                (8,  0.008, 0.99, 20_000),
    "bins_20":               (20, 0.008, 0.99, 20_000),
    "alpha_0.05":            (12, 0.05,  0.99, 20_000),
    "gamma_0.55":            (12, 0.008, 0.55, 20_000),
    "alpha_0.05_gamma_0.55": (12, 0.05,  0.55, 20_000),
    "extended_100k":         (12, 0.008, 0.99, 100_000),
    "bins_20_100k":          (20, 0.008, 0.99, 100_000),
}

if __name__ == "__main__":
    rows = []
    for name, (bins, alpha, gamma, n_episodes) in CASES.items():
        s = greedy_scores(bins, alpha, gamma, n_episodes)
        rows.append({"experiment": name, "bins": bins, "alpha": alpha, "gamma": gamma,
                     "episodes": n_episodes, "n_seeds": N_SEEDS,
                     "greedy_mean": round(s.mean(), 1),
                     "std_between_seeds": round(s.std(ddof=1), 1),
                     "ci95": round(1.96 * s.std(ddof=1) / np.sqrt(N_SEEDS), 1),
                     "best_seed": round(s.max(), 1),
                     "seeds_above_-110_pct": round(100 * np.mean(s >= -110), 1)})
        print(rows[-1], flush=True)
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / "robustness_all.csv", index=False)
