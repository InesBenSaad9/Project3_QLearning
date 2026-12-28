"""
make_figures.py - Task 5 / Experiments B: figures and GIF
=========================================================
Reads results/runs.npz (written by run_experiments.py) and writes to figures/:

    epsilon_schedules.png   epsilon as a function of the episode
    learning_curves.png     training reward, mean over the 3 seeds
    greedy_scores.png       greedy score of every seed and mean per configuration
    mountaincar_greedy.gif  one greedy episode with the best Q-table of Task 5

Usage:  python make_figures.py
"""
import sys
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "task3-qlearning"))
from qagent import choose_action, log_schedule, make_discretizer  # noqa: E402

from run_experiments import BINS, CONFIGS, N_EPISODES, RESULTS, SEEDS  # noqa: E402

FIGURES = HERE / "figures"
LABELS = {
    "base": "Base (decay 100, ε min 0.01)",
    "decay10": "decay 10",
    "epsmin01": "ε min 0.1",
}
COLORS = {"base": "#257de0", "decay10": "#f47230", "epsmin01": "#00b894"}
PAPER = {"base": -108, "decay10": -109, "epsmin01": -166}
INK, MUTED = "#191919", "#666666"

plt.rcParams.update({
    "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#cccccc",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "axes.axisbelow": True,
    "axes.titlelocation": "left", "axes.titleweight": "bold",
    "legend.frameon": False,
})


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name, dpi=150, bbox_inches="tight")


def plot_epsilon():
    episodes = np.arange(2000)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    # Drawn last = on top: the base curve hides epsmin01 until it flattens at 0.1
    for name in ("epsmin01", "base", "decay10"):
        cfg = CONFIGS[name]
        eps = [log_schedule(t, cfg["eps_min"], cfg["decay"]) for t in episodes]
        ax.plot(episodes + 1, eps, color=COLORS[name], lw=2, label=LABELS[name])
    ax.set(xscale="log", xlabel="Episode (log scale)", ylabel="ε (share of random actions)",
           title="ε over the episodes: decay sets when it falls, ε min where it stops")
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
    ax.legend(loc="lower left")
    save(fig, "epsilon_schedules.png")
    return fig


def plot_learning_curves(runs, window=500):
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(window, N_EPISODES + 1)
    kernel = np.ones(window) / window
    for name in CONFIGS:
        curves = np.array([np.convolve(runs[f"{name}_{s}_rewards"], kernel, "valid")
                           for s in SEEDS])
        mean = curves.mean(axis=0)
        ax.fill_between(x, curves.min(axis=0), curves.max(axis=0),
                        color=COLORS[name], alpha=0.13, lw=0)
        ax.plot(x, mean, color=COLORS[name], lw=2, label=LABELS[name])
    ax.set(xlabel="Episode", ylabel=f"Reward ({window}-episode moving average)",
           xlim=(0, N_EPISODES),
           title="Training reward: mean of 3 seeds (band = min to max)")
    ax.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.27))
    save(fig, "learning_curves.png")
    return fig


def plot_greedy_scores(runs):
    fig, ax = plt.subplots(figsize=(9, 4))
    for y, name in enumerate(reversed(CONFIGS)):
        means = [runs[f"{name}_{s}_scores"].mean() for s in SEEDS]
        ax.scatter(means, [y] * len(means), s=70, color=COLORS[name],
                   edgecolor="white", lw=1.5, zorder=3)
        ax.plot([np.mean(means)] * 2, [y - 0.24, y + 0.24], color=INK, lw=2.5, zorder=2)
        ax.text(np.mean(means), y + 0.29, f"{np.mean(means):.1f}", ha="center", color=INK)
        ax.scatter(PAPER[name], y, marker="D", s=55, facecolor="white",
                   edgecolor=MUTED, lw=1.5, zorder=3)
    ax.scatter([], [], s=70, color=MUTED, label="One seed (500 greedy episodes)")
    ax.plot([], [], color=INK, lw=2.5, label="Mean of the 3 seeds")
    ax.scatter([], [], marker="D", s=55, facecolor="white", edgecolor=MUTED, lw=1.5,
               label="Paper")
    ax.set_yticks(range(len(CONFIGS)), [LABELS[n] for n in reversed(CONFIGS)], color=INK)
    ax.set(ylim=(-0.5, len(CONFIGS) - 0.3), xlabel="Greedy score (higher is better)",
           title="Greedy score per configuration")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.4, -0.38))
    save(fig, "greedy_scores.png")
    return fig


def best_run(runs):
    """(config, seed) with the best mean greedy score."""
    return max(((n, s) for n in CONFIGS for s in SEEDS),
               key=lambda ns: runs[f"{ns[0]}_{ns[1]}_scores"].mean())


def make_gif(runs, fps=25):
    """Film one greedy episode (epsilon = 0) and return its number of steps.

    The starting position is the one that gave the median score in the
    evaluation, so the GIF shows a typical episode and not the best one.
    """
    name, seed = best_run(runs)
    scores = runs[f"{name}_{seed}_scores"]
    reset_seed = 1000 + seed + int(np.argmin(np.abs(scores - np.median(scores))))
    Q = runs[f"{name}_{seed}_Q"]
    env = gym.make("MountainCar-v0", render_mode="rgb_array")
    discretize = make_discretizer(env.observation_space.low,
                                  env.observation_space.high, BINS)
    rng = np.random.default_rng(reset_seed)
    font = ImageFont.load_default(size=18)
    actions = ["push left", "no push", "push right"]

    def frame(text):
        img = Image.fromarray(env.render())
        ImageDraw.Draw(img).text((14, 12), text, fill=INK, font=font)
        return img.quantize(64, dither=Image.Dither.NONE)

    obs, _ = env.reset(seed=reset_seed)
    frames, steps, terminated, truncated = [frame("Step 0")], 0, False, False
    while not (terminated or truncated):
        action = choose_action(Q, discretize(obs), 0.0, rng)
        obs, _, terminated, truncated, _ = env.step(action)
        steps += 1
        frames.append(frame(f"Step {steps}   {actions[action]}"))
    end = "flag reached" if terminated else "time limit"
    frames.append(frame(f"Step {steps}   {end}"))
    env.close()

    FIGURES.mkdir(exist_ok=True)
    ms = 1000 // fps
    frames[0].save(FIGURES / "mountaincar_greedy.gif", save_all=True,
                   append_images=frames[1:], loop=0,
                   duration=[ms] * (len(frames) - 1) + [1500])
    print(f"GIF: {LABELS[name]}, seed {seed}: {end} in {steps} steps")
    return steps


if __name__ == "__main__":
    runs = np.load(RESULTS / "runs.npz")
    plot_epsilon()
    plot_learning_curves(runs)
    plot_greedy_scores(runs)
    make_gif(runs)
