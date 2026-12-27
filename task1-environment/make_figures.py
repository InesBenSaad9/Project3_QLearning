"""
make_figures.py - Figures of Task 1 (called by env_baseline.py)
Figures are written in French (figures/fr, for the report) and English (figures/en).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm

import env_baseline as eb

FIGURES = Path(__file__).resolve().parent / "figures"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLORS = {"random": "#257de0", "always_right": "#f47230", "momentum": "#00b894"}
NAMES = {
    "fr": {"random": "aléatoire", "always_right": "toujours à droite", "momentum": "élan"},
    "en": {"random": "random", "always_right": "always right", "momentum": "momentum"},
}
STYLE = {
    "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
}


def decimal_commas(ax):
    """French number format on linear axes (0,5 instead of 0.5)."""
    for axis in (ax.xaxis, ax.yaxis):
        if axis.get_scale() == "linear" and len(axis.get_ticklocs()):
            axis.set_major_formatter(lambda v, _: f"{v:g}".replace("-", "−").replace(".", ","))


def height(x):
    """Height of the hill, as drawn by Gymnasium."""
    return 0.45 * np.sin(3 * x) + 0.55


def fig_environment(lang):
    fr = lang == "fr"
    x = np.linspace(-1.2, 0.6, 400)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.fill_between(x, height(x), -0.12, color="#f0f0ee")
    ax.plot(x, height(x), color=INK, lw=2)

    start = np.linspace(-0.6, -0.4, 50)
    ax.plot(start, height(start), color=COLORS["random"], lw=7, solid_capstyle="round")
    ax.text(-0.5, -0.03, "départ : [−0,6 ; −0,4], vitesse 0" if fr
            else "start: [−0.6, −0.4], velocity 0", ha="center", va="center")

    # Car at rest at the bottom, with the two pushing actions
    ax.add_patch(plt.Rectangle((-0.565, 0.135), 0.13, 0.075, color=INK, zorder=3))
    ax.scatter([-0.535, -0.465], [0.13, 0.13], s=70, color=MUTED, zorder=4)
    arrow = dict(arrowstyle="-|>", color=INK, lw=1.8)
    ax.annotate("", (-0.76, 0.40), (-0.60, 0.40), arrowprops=arrow)
    ax.annotate("", (-0.24, 0.40), (-0.40, 0.40), arrowprops=arrow)
    ax.text(-0.68, 0.45, "0 : gauche" if fr else "0: left", ha="center")
    ax.text(-0.50, 0.40, "1 : rien" if fr else "1: none", ha="center", va="center")
    ax.text(-0.32, 0.45, "2 : droite" if fr else "2: right", ha="center")

    ax.plot([0.5, 0.5], [height(0.5), 1.25], color=INK, lw=1.5)
    ax.fill([0.5, 0.5, 0.58], [1.25, 1.15, 1.20], color=COLORS["always_right"])
    ax.text(0.47, 1.20, "drapeau : position ≥ 0,5" if fr else "flag: position ≥ 0.5",
            ha="right", va="center")
    ax.text(-1.18, 0.98, "mur : x = −1,2" if fr else "wall: x = −1.2", va="center")

    ax.set(xlim=(-1.22, 0.62), ylim=(-0.12, 1.32), xlabel="Position x",
           xticks=[-1.2, -0.9, -0.52, -0.2, 0.1, 0.5], yticks=[])
    ax.set_xticklabels([f"{v:g}".replace("-", "−").replace(".", "," if fr else ".")
                        for v in ax.get_xticks()])
    ax.spines["left"].set_visible(False)
    return fig


def fig_trajectories(lang):
    """Same start (reset seed 1042), three policies that do not learn."""
    fr = lang == "fr"
    env = eb.make_env()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axhline(0.5, color=INK, lw=1, ls="--")
    ax.text(200, 0.52, "drapeau" if fr else "flag", ha="right", va="bottom")
    for name, policy in eb.POLICIES.items():
        reward, success, traj = eb.run_episode(env, policy, np.random.default_rng(1042), 1042)
        ax.plot(traj[:, 0], color=COLORS[name], lw=2, label=NAMES[lang][name])
        if success:
            ax.scatter(len(traj) - 1, traj[-1, 0], s=60, color=COLORS[name],
                       edgecolor="white", linewidth=2, zorder=4)
            ax.text(len(traj) + 3, 0.40, f"{'arrivée au pas' if fr else 'flag reached at step'}"
                    f" {len(traj) - 1}", va="center")
    env.close()
    ax.set(xlabel="Pas de temps" if fr else "Time step", ylabel="Position x",
           xlim=(0, 200), ylim=(-1.25, 0.65))
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(title="Politique" if fr else "Policy", frameon=False, ncol=3,
              loc="lower center", bbox_to_anchor=(0.5, 1.0))
    return fig


def fig_max_position(lang, episodes):
    """How far to the right does the random agent get?"""
    fr = lang == "fr"
    best = episodes.loc[episodes.policy == "random", "max_position"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.hist(best, bins=np.arange(-0.60, 0.0, 0.02), color=COLORS["random"],
            edgecolor="white", linewidth=1.5)
    ax.axvline(0.5, color=INK, lw=1, ls="--")
    top = ax.get_ylim()[1]
    ax.text(0.49, top * 0.95, "drapeau" if fr else "flag", ha="right", va="top")
    record = f"{best.max():.2f}".replace("-", "−")
    ax.annotate((f"meilleur épisode : {record.replace('.', ',')}" if fr
                 else f"best episode: {record}"),
                (best.max(), top * 0.02), (best.max() + 0.06, top * 0.35),
                arrowprops=dict(arrowstyle="-", color=MUTED), va="center")
    ax.set(xlim=(-0.6, 0.6),
           xlabel="Position maximale atteinte pendant l’épisode" if fr
           else "Furthest position reached during the episode",
           ylabel="Nombre d’épisodes" if fr else "Number of episodes")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    return fig


def fig_visits(lang, visits):
    """Cells of the 12 x 12 grid visited by the random agent."""
    fr = lang == "fr"
    cmap = LinearSegmentedColormap.from_list("blue", ["#d6e6fa", "#257de0", "#0b2f5e"])
    cmap.set_bad("#f3f3f1")
    grid = np.ma.masked_equal(visits.T, 0)
    fig, ax = plt.subplots(figsize=(7, 4.4))
    mesh = ax.pcolormesh(np.linspace(-1.2, 0.6, 13), np.linspace(-0.07, 0.07, 13), grid,
                         cmap=cmap, norm=LogNorm(1, visits.max()), edgecolor="white", lw=1.5)
    ax.axvline(0.5, color=INK, lw=1, ls="--")
    ax.text(0.485, 0.06, "drapeau" if fr else "flag", ha="right", va="center")
    ax.set(xlabel="Position x", ylabel="Vitesse v" if fr else "Velocity v")
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    fig.colorbar(mesh, label="Visites (échelle log)" if fr else "Visits (log scale)")
    return fig


def make_all(episodes, summary, visits, facts):
    for lang in ("fr", "en"):
        folder = FIGURES / lang
        folder.mkdir(parents=True, exist_ok=True)
        with plt.rc_context(STYLE):
            figures = {
                "fig1_environment": fig_environment(lang),
                "fig2_trajectories": fig_trajectories(lang),
                "fig3_random_max_position": fig_max_position(lang, episodes),
                "fig4_random_visits": fig_visits(lang, visits["random"]),
            }
            for name, fig in figures.items():
                if lang == "fr":
                    decimal_commas(fig.axes[0])
                fig.savefig(folder / f"{name}.png", dpi=200, bbox_inches="tight")
                plt.close(fig)
