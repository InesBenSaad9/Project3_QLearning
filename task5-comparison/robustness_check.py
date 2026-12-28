"""
robustness_check.py - Task 5 / Experiments B: same comparison on 200 seeds
==========================================================================
Three seeds are too few to rank the configurations, because the score changes a
lot from one seed to the next. This script repeats the comparison on 200 seeds
with a compiled (numba) copy of the environment and of the Task 3 algorithm.
The random numbers differ from Gymnasium, so only the averages are comparable.

In `train()`, `decay` drives BOTH epsilon and alpha. The last two rows separate
the two effects by changing one decay at a time.

Usage:  pip install numba ; python robustness_check.py     (2 to 5 min)
Output: results/robustness.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange

RESULTS = Path(__file__).resolve().parent / "results"
N_SEEDS, N_EPISODES, N_EVAL = 200, 20_000, 500
ALPHA_MIN, GAMMA, BINS, MAX_STEPS = 0.008, 0.99, 12, 200


@njit
def log_schedule(t, minimum, decay):
    return max(minimum, min(1.0, 1.0 - np.log10((t + 1) / decay)))


@njit
def bucket(x, low, high):
    return min(BINS - 1, max(0, int((x - low) / (high - low) * BINS)))


@njit
def episode(Q, epsilon, alpha):
    """Play one episode; learns only if alpha > 0. Returns the total reward."""
    pos, vel = np.random.uniform(-0.6, -0.4), 0.0
    i, j = bucket(pos, -1.2, 0.6), bucket(vel, -0.07, 0.07)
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
        ni, nj = bucket(pos, -1.2, 0.6), bucket(vel, -0.07, 0.07)
        if alpha > 0:
            target = -1.0 if done else -1.0 + GAMMA * Q[ni, nj].max()
            Q[i, j, action] += alpha * (target - Q[i, j, action])
        i, j = ni, nj
        if done:
            break
    return -step


@njit(parallel=True)
def greedy_scores(eps_decay, eps_min, alpha_decay):
    """Mean greedy score of each independently trained agent."""
    out = np.empty(N_SEEDS)
    for k in prange(N_SEEDS):
        np.random.seed(k)
        Q = np.zeros((BINS, BINS, 3))
        for t in range(N_EPISODES):
            episode(Q, log_schedule(t, eps_min, eps_decay),
                    log_schedule(t, ALPHA_MIN, alpha_decay))
        total = 0
        for _ in range(N_EVAL):
            total += episode(Q, 0.0, 0.0)
        out[k] = total / N_EVAL
    return out


if __name__ == "__main__":
    cases = [
        ("Base (decay 100, eps_min 0.01)", 100.0, 0.01, 100.0),
        ("decay 10", 10.0, 0.01, 10.0),
        ("eps_min 0.1", 100.0, 0.1, 100.0),
        ("decay 10 on epsilon only", 10.0, 0.01, 100.0),
        ("decay 10 on alpha only", 100.0, 0.01, 10.0),
    ]
    rows = []
    for label, eps_decay, eps_min, alpha_decay in cases:
        s = greedy_scores(eps_decay, eps_min, alpha_decay)
        rows.append({"config": label, "eps_decay": int(eps_decay), "eps_min": eps_min,
                     "alpha_decay": int(alpha_decay), "n_seeds": N_SEEDS,
                     "greedy_mean": round(s.mean(), 1),
                     "std_between_seeds": round(s.std(ddof=1), 1),
                     "ci95": round(1.96 * s.std(ddof=1) / np.sqrt(N_SEEDS), 1)})
        print(rows[-1], flush=True)
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / "robustness.csv", index=False)
