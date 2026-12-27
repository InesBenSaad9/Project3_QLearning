"""
check_results.py - Task 6: compare the final rerun with the scores each task reported
=====================================================================================
Reads results/rerun.csv (written by rerun_all.py) and checks it, score by score,
against the values published by Tasks 3, 4 and 5. Exits with an error on a mismatch.

Usage:  python task6-integration/check_results.py
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
TOLERANCE = 0.051      # Task 4 reported its scores with one decimal

# Greedy scores as published by each task: {experiment: {seed: score}}
REPORTED = {
    "Task 3 notebook": {
        "reference": {42: -122.22, 123: -183.47, 2024: -115.69, 7: -153.33, 99: -146.29},
        "exponential": {42: -179.41, 123: -140.98, 2024: -154.85, 7: -150.57, 99: -151.97},
        "extended_100k": {42: -170.78, 123: -143.13, 7: -134.90},
    },
    "Task 4 README": {
        "reference": {42: -122.2, 123: -183.5, 7: -153.3},
        "alpha_0.05": {42: -175.6, 123: -165.6, 7: -125.7},
        "gamma_0.55": {42: -144.8, 123: -166.4, 7: -197.9},
    },
}


def task5_scores():
    """Read the scores that Task 5 saved in its own CSV file."""
    names = {"base": "reference", "decay10": "decay_10", "epsmin01": "eps_min_0.1"}
    runs = pd.read_csv(HERE.parent / "task5-comparison" / "results" / "runs.csv")
    scores = {}
    for row in runs.itertuples():
        scores.setdefault(names[row.config], {})[row.seed] = row.greedy_mean
    return scores


def main():
    rerun = pd.read_csv(HERE / "results" / "rerun.csv")
    rerun = rerun.set_index(["experiment", "seed"])["greedy_mean"]
    checked = failed = 0
    for source, experiments in {**REPORTED, "Task 5 runs.csv": task5_scores()}.items():
        for name, scores in experiments.items():
            for seed, value in scores.items():
                ok = abs(rerun[name, seed] - value) <= TOLERANCE
                checked, failed = checked + 1, failed + (not ok)
                print(f"{'ok ' if ok else 'BAD'} {source:16s} {name:14s} seed {seed:4d}  "
                      f"reported {value:8.2f}  rerun {rerun[name, seed]:8.2f}")
    print(f"\n{checked - failed} / {checked} reported scores reproduced")
    return failed


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
