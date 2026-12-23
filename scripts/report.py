"""Draw the figures from results/*.json."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import RESULTS, ROOT  # noqa: E402

FIGURES = ROOT / "figures"
SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#c2c2c2"


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def titles(fig, title, subtitle):
    height = fig.get_size_inches()[1]
    fig.text(0.02, 1 - 0.12 / height, title, fontsize=13, weight="bold", color=INK, va="top")
    fig.text(0.02, 1 - 0.40 / height, subtitle, fontsize=10, color=MUTED, va="top")


def clean(ax):
    ax.set_facecolor(SURFACE)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=MUTED, labelsize=10)
    ax.set_axisbelow(True)


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def mixes(result):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.9), sharey=True, facecolor=SURFACE)
    titles(fig, "The equilibrium skips the center, but the data can't rule it out",
           "Share of kicks or dives in each direction. Lines are 95% bootstrap intervals.")
    where = np.arange(3)
    for ax, player, name in zip(axes, ("kicker", "keeper"), ("Kickers", "Keepers")):
        clean(ax)
        actual, best = np.array(result["observed"][player]), result[player]
        share = np.array(best["estimate"])
        ax.bar(where - 0.19, actual, 0.36, color=BLUE, label="World Cup kicks")
        ax.bar(where + 0.19, share, 0.36, color=ORANGE, label="Equilibrium")
        ax.vlines(where + 0.19, best["low"], best["high"], color=INK, lw=1.2)
        for x, value, other in zip(where, actual, share):
            ax.text(x - 0.19, 0.015, f"{value:.0%}", ha="center", color=SURFACE, fontsize=10)
            beside = 0.05 if other < 0.05 else 0  # keep the label off the interval line
            ax.text(x + 0.19 + beside, 0.015, f"{other:.0%}", ha="left" if beside else "center",
                    color=INK, fontsize=10)
        ax.set_xticks(where, ["Left", "Center", "Right"], color=INK)
        ax.set_title(name, fontsize=11, color=INK, loc="left")
        ax.set_yticks([])
        ax.axhline(0, color=GRAY, lw=1)
    axes[1].legend(frameon=False, fontsize=10, loc="upper right", bbox_to_anchor=(1.0, 1.2), ncols=2)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.74, bottom=0.09, wspace=0.08)
    save(fig, "mixes")


def first_mover(result):
    orders = result["regression"]
    pooled = result["equilibrium_pooled"]
    rows = [
        (f"Actual shootouts ({result['record']['wins']} of {result['record']['shootouts']})", result["record"]),
        ("Equilibrium, one matrix per score", result["equilibrium_by_state"]),
        ("Equilibrium, one matrix for all", {"estimate": pooled, "low": pooled, "high": pooled}),
        ("Regression, ABAB order", orders["abab"]),
        ("Regression, ABBA order", orders["abba"]),
        ("Regression, catch-up order", orders["catch_up"]),
    ][::-1]
    fig, ax = plt.subplots(figsize=(8, 3.6), facecolor=SURFACE)
    clean(ax)
    titles(fig, "No first-mover advantage shows up",
           "Chance that the team kicking first wins, with 95% intervals")
    ax.axvline(0.5, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=0)
    for y, (_, row) in enumerate(rows):
        ax.hlines(y, row["low"], row["high"], color=BLUE, lw=2)
        ax.plot(row["estimate"], y, "o", color=BLUE, ms=8, mec=SURFACE, mew=1.5)
        ax.text(0.86, y, f"{row['estimate']:.0%}", va="center", ha="right", color=INK, fontsize=10)
    ax.set_yticks(range(len(rows)), [label for label, _ in rows], color=INK)
    ax.set_xlim(0.2, 0.87)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(axis="x", color=GRID, lw=0.8)
    fig.subplots_adjust(left=0.34, right=0.98, top=0.82, bottom=0.09)
    save(fig, "first_mover")


def quantal(result):
    grid, fit = np.array(result["grid"]), result["fit"]
    curve = np.array(result["log_likelihood"])
    course = np.array([u["log_likelihood"] for u in result["undamped"]])
    floor = curve.max() - 5
    fig, ax = plt.subplots(figsize=(8, 3.9), facecolor=SURFACE)
    clean(ax)
    titles(fig, "The course fit picked a point where its solver had failed",
           "Log-likelihood of the quantal response model at each precision λ")
    ax.axvspan(fit["low"], fit["high"], color=GRID, alpha=0.6, lw=0, zorder=0)
    ax.text(fit["low"] + 0.08, floor + 0.15, "95% interval", color=MUTED, fontsize=9)
    ax.plot(grid, curve, color=BLUE, lw=2, zorder=3, label="Damped, checked for convergence")
    seen = course >= floor
    ax.plot(grid[seen], course[seen], "o", color=ORANGE, ms=5, mec=SURFACE, mew=0.6, zorder=2,
            label="Course iteration")
    for lam, top, name in ((fit["lam"], fit["log_likelihood"], "Best fit"),
                           (result["undamped_best"], course.max(), "Course fit")):
        ax.annotate(f"{name}\nλ = {lam:.1f}", (lam, top), xytext=(0, 9), textcoords="offset points",
                    ha="center", color=INK, fontsize=10)
    ax.set_ylim(floor, curve.max() + 1.1)
    ax.set_xlim(1.5, 10)
    ax.set_xlabel("Precision λ (0 is random play, large values approach the equilibrium)",
                  color=MUTED, fontsize=10)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=10, loc="lower center", bbox_to_anchor=(0.45, 0.0))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.83, bottom=0.14)
    save(fig, "quantal_response")


if __name__ == "__main__":
    mixes(load("equilibrium"))
    first_mover(load("first_mover"))
    quantal(load("quantal_response"))
