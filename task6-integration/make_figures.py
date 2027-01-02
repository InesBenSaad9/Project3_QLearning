"""
make_figures.py - Task 6: figures of the report and the slides built from the rerun
===================================================================================
Reads results/rerun.npz, results/robustness_all.csv and task5-comparison/results/,
and writes to rapport/figures/:

    learned_policy.png                greedy policy and one trajectory of the best agent
    learning_curves_alpha_gamma.png   Experiments A, mean of 3 seeds
    all_configurations.png            200-seed score of every configuration vs the paper

It also copies there the figures of Tasks 1, 2 and 5 used in the report, so that the
rapport/ folder compiles on its own (Overleaf included).

Usage:  python task6-integration/make_figures.py
"""
import shutil
import sys
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "task3-qlearning"))
from qagent import choose_action, make_discretizer  # noqa: E402

FIGURES = ROOT / "rapport" / "figures"
BLUE, ORANGE, GREEN, PURPLE = "#257de0", "#f47230", "#00b894", "#8e5bd0"
INK, MUTED = "#191919", "#666666"
SEEDS = (42, 123, 7)
TEAM_FIGURES = {
    "task1_environment.png": "task1-environment/figures/en/fig1_environment.png",
    "task1_trajectories.png": "task1-environment/figures/en/fig2_trajectories.png",
    "task1_random_visits.png": "task1-environment/figures/en/fig4_random_visits.png",
    "task2_discretization_grids.png": "task2-discretization/discretization_grids.png",
    "task5_epsilon_schedules.png": "task5-comparison/figures/epsilon_schedules.png",
    "task5_learning_curves.png": "task5-comparison/figures/learning_curves.png",
}

# Same style as Tasks 1 and 5
plt.rcParams.update({
    "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#cccccc",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "axes.axisbelow": True,
    "axes.titlelocation": "left", "axes.titleweight": "bold",
    "legend.frameon": False,
})


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, dpi=170, bbox_inches="tight")
    plt.close(fig)


def copy_team_figures():
    FIGURES.mkdir(parents=True, exist_ok=True)
    for name, source in TEAM_FIGURES.items():
        shutil.copyfile(ROOT / source, FIGURES / name)


def learned_policy(runs, experiment="reference", seed=2024):
    Q = runs[f"{experiment}|{seed}|Q"]
    env = gym.make("MountainCar-v0")
    low, high = env.observation_space.low, env.observation_space.high
    discretize = make_discretizer(low, high, Q.shape[:2])

    rng = np.random.default_rng(42)
    obs, _ = env.reset(seed=42)
    path, done = [obs], False
    while not done:
        action = choose_action(Q, discretize(obs), 0.0, rng)
        obs, _, terminated, truncated, _ = env.step(action)
        path.append(obs)
        done = terminated or truncated
    path = np.array(path)

    policy = np.argmax(Q, axis=2).astype(float)
    policy[np.all(Q == 0, axis=2)] = np.nan
    extent = (low[0], high[0], low[1], high[1])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    colors = [BLUE, "#d5d5d2", ORANGE]
    axes[0].imshow(policy.T, origin="lower", extent=extent, aspect="auto",
                   cmap=ListedColormap(colors), vmin=0, vmax=2)
    axes[0].grid(False)
    axes[0].legend(handles=[Patch(color=c, label=t) for c, t in
                            zip(colors, ("push left", "do nothing", "push right"))],
                   ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    axes[0].set(title="Preferred action", xlabel="Position", ylabel="Velocity")
    axes[1].plot(path[:, 0], path[:, 1], color=INK, lw=1.8)
    axes[1].plot(*path[0], "o", color=BLUE, ms=8)
    axes[1].annotate("start", path[0], xytext=(6, 8), textcoords="offset points")
    axes[1].axvline(0.5, color=GREEN, ls="--")
    axes[1].text(0.48, -0.062, "flag", color="#00805f", ha="right")
    axes[1].set(title=f"One episode: flag reached in {len(path) - 1} steps"
                if terminated else "One episode", xlabel="Position",
                xlim=(low[0], high[0]))
    fig.tight_layout()
    save(fig, "learned_policy.png")


def curves_alpha_gamma(runs):
    cases = {"reference": ("α = 0.008, γ = 0.99 (reference)", BLUE),
             "alpha_0.05": ("α = 0.05, γ = 0.99", ORANGE),
             "gamma_0.55": ("α = 0.008, γ = 0.55", GREEN),
             "alpha_0.05_gamma_0.55": ("α = 0.05, γ = 0.55", PURPLE)}
    window = 500
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for name, (label, color) in cases.items():
        curves = np.array([np.convolve(runs[f"{name}|{s}|rewards"],
                                       np.ones(window) / window, "valid") for s in SEEDS])
        x = np.arange(window, window + curves.shape[1])
        ax.fill_between(x, curves.min(0), curves.max(0), color=color, alpha=0.12, lw=0)
        ax.plot(x, curves.mean(0), color=color, lw=1.8, label=label)
    ax.set(xlabel="Episode", ylabel=f"Reward ({window}-episode moving average)",
           xlim=(0, 20_000))
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    save(fig, "learning_curves_alpha_gamma.png")


def all_configurations():
    a = pd.read_csv(HERE / "results" / "robustness_all.csv").set_index("experiment")
    b = pd.read_csv(ROOT / "task5-comparison" / "results" / "robustness.csv")
    b = b.set_index("config")
    # label, row, score in the paper (None if not tested there)
    rows = [("Reference", a.loc["reference"], -108),
            ("decay 10", b.loc["decay 10"], -109),
            ("ε min 0.1", b.loc["eps_min 0.1"], -166),
            ("α = 0.05", a.loc["alpha_0.05"], -164),
            ("γ = 0.55", a.loc["gamma_0.55"], -200),
            ("8 × 8 grid", a.loc["bins_8"], None),
            ("20 × 20 grid", a.loc["bins_20"], None),
            ("100,000 episodes", a.loc["extended_100k"], None),
            ("decay 10 on ε only", b.loc["decay 10 on epsilon only"], None)]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for y, (label, row, paper) in enumerate(rows):
        ax.errorbar(row.greedy_mean, y, xerr=row.ci95, fmt="o", color=BLUE, ms=7,
                    capsize=3, label="Ours: mean of 200 seeds, 95% CI" if y == 0 else None)
        ax.text(row.greedy_mean, y - 0.28, f"{row.greedy_mean:.0f}", ha="center",
                fontsize=9.5)
        if paper is not None:
            ax.plot(paper, y, "D", mfc="white", mec=INK, ms=7,
                    label="Paper (Chavali et al.)" if y == 0 else None)
    ax.axvline(-110, color=GREEN, ls="--", lw=1.4, label="Solved threshold (−110)")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.tick_params(axis="y", labelcolor=INK, length=0)
    ax.set(xlabel="Greedy score (higher is better)", xlim=(-204, -100),
           ylim=(len(rows) - 0.5, -0.7))
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.42, -0.14), fontsize=10)
    save(fig, "all_configurations.png")


def main():
    runs = np.load(HERE / "results" / "rerun.npz")
    copy_team_figures()
    learned_policy(runs)
    curves_alpha_gamma(runs)
    all_configurations()


if __name__ == "__main__":
    main()
