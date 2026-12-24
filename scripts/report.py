"""Turn results/*.json into the figures and results/summary.json."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.special import expit  # noqa: E402

from common import RESULTS, ROOT  # noqa: E402
from penalty.shootout import first_team_wins  # noqa: E402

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
                    color=INK, fontsize=10,
                    bbox={"facecolor": SURFACE if beside else ORANGE, "lw": 0, "pad": 1})
        ax.set_xticks(where, ["Left", "Center", "Right"], color=INK)
        ax.set_title(name, fontsize=11, color=INK, loc="left")
        ax.set_yticks([])
        ax.axhline(0, color=GRAY, lw=1)
    axes[1].legend(frameon=False, fontsize=10, loc="upper right", bbox_to_anchor=(1.0, 1.2), ncols=2)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.74, bottom=0.09, wspace=0.08)
    save(fig, "mixes")


def intervals(name, rows, title, subtitle, xlim, ticks, left, reference=None):
    """One row per estimate: a dot, its 95% interval and the value at the right."""
    height = 1.05 + 0.4 * len(rows)
    fig, ax = plt.subplots(figsize=(8, height), facecolor=SURFACE)
    clean(ax)
    titles(fig, title, subtitle)
    if reference is not None:
        ax.axvline(reference, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=0)
    for y, (_, row) in enumerate(rows[::-1]):
        ax.hlines(y, row["low"], row["high"], color=BLUE, lw=2)
        ax.plot(row["estimate"], y, "o", color=BLUE, ms=8, mec=SURFACE, mew=1.5)
        ax.text(1.01, y, f"{row['estimate']:.0%}", transform=ax.get_yaxis_transform(),
                va="center", color=INK, fontsize=10)
    ax.set_yticks(range(len(rows)), [label for label, _ in rows[::-1]], color=INK)
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(axis="x", color=GRID, lw=0.8)
    fig.subplots_adjust(left=left, right=0.93, top=1 - 0.7 / height, bottom=0.32 / height)
    save(fig, name)


def pressure(result):
    rates = result["rates"]
    kinds = [("A goal wins the shootout", "won_if_scored"), ("Neither", "ordinary"),
             ("A miss loses the shootout", "lost_if_missed"),
             ("Course flag, both together", "flagged")]
    rows = [(f"{label} ({rates[k]['goals']} of {rates[k]['kicks']})", rates[k]) for label, k in kinds]
    intervals("pressure", rows, "Kicks to win went in; kicks to survive often did not",
              "Exploratory. Scoring rate by what the kick could decide, with 95% Wilson intervals",
              (0.15, 1.01), [0.2, 0.4, 0.6, 0.8, 1.0], 0.41)


def first_mover(result):
    record, pooled = result["record"], result["equilibrium_one_matrix"]
    rows = [
        (f"Actual shootouts ({record['wins']} of {record['shootouts']})", record),
        ("Equilibrium, one matrix per score", result["equilibrium"]["pooled"]),
        ("Equilibrium, one matrix for all", {"estimate": pooled, "low": pooled, "high": pooled}),
        ("Regression, ABAB", result["regression"]["abab"]),
        ("Rates by kind of kick, ABAB", result["kick_types"]["abab"]),
        ("Rates by kind of kick, ABBA", result["kick_types"]["abba"]),
    ]
    intervals("first_mover", rows, "No first-mover advantage shows up",
              "Chance that the team kicking first wins, with 95% intervals",
              (0.28, 0.72), [0.3, 0.4, 0.5, 0.6, 0.7], 0.33, reference=0.5)


def split_regression_abab(press):
    """The first team's chance when the regression has a separate effect for each kind of kick."""
    beta = [t["coefficient"] for t in press["split_regression"]["terms"].values()]

    def rule(_kicker, lead, must_score, match_point):
        return float(expit(np.dot(beta, [1, lead < 0, lead > 0, must_score, match_point])))

    return first_team_wins(rule)


def summary():
    """The estimates quoted in the README, as written there. tests/test_readme.py checks them."""
    game, quantal, joint = load("equilibrium"), load("quantal_response"), load("quantal_joint")
    robust, press, first = load("robust"), load("pressure"), load("first_mover")

    def share(row):
        return f"{100 * row['estimate']:.1f}% [{100 * row['low']:.1f}, {100 * row['high']:.1f}]"

    def mix(values):
        return "(" + ", ".join(f"{abs(v):.3f}" if abs(v) > 5e-4 else "0" for v in values) + ")"

    seen, value, fit = game["observed"], game["value"], quantal["fit"]
    split = press["comparisons"]["lost_if_missed - won_if_scored"]
    terms = press["course_regression"]["terms"]
    orders, course, kinds = (first[k] for k in ("regression", "regression_course", "kick_types"))
    rates = press["rates"]
    return {
        "kicks": f"{game['kicks']} kicks", "shootouts": f"{game['shootouts']} World Cup shootouts",
        "value": f"{value['estimate']:.3f}",
        "value interval": f"[{value['low']:.3f}, {value['high']:.3f}]",
        "scoring rate": f"{game['scoring_rate']:.3f}",
        "kicker mix": mix(game["kicker"]["estimate"]), "keeper mix": mix(game["keeper"]["estimate"]),
        "observed kicker mix": mix(seen["kicker"]), "observed keeper mix": mix(seen["keeper"]),
        "center shots": f"{seen['kicker'][1]:.0%} of shots",
        "center upper limit": f"{game['kicker']['high'][1]:.0%}",
        "center resamples": f"{game['resamples_where_kicker_uses_center']:.0%} of resamples",
        "center rate": f"{seen['scoring_rate_by_shot'][1]:.0%} down the middle",
        "left rate": f"{seen['scoring_rate_by_shot'][0]:.0%} to the left",
        "right rate": f"{seen['scoring_rate_by_shot'][2]:.0%} to the right",
        "equal rates": f"$p = {seen['equal_rates_by_shot_p']:.2f}$",
        "matches": f"{seen['match_rate']:.0%} of the time",
        "matches expected": f"{seen['match_rate_if_independent']:.0%} if",
        "independence": f"$p = {seen['independence_p']:.3f}$",
        "must": f"{rates['lost_if_missed']['goals']} of {rates['lost_if_missed']['kicks']}",
        "match": f"{rates['won_if_scored']['goals']} of {rates['won_if_scored']['kicks']}",
        "other": f"{rates['ordinary']['estimate']:.0%} of all other kicks",
        "split p": f"$p = {split['fisher_p']:.4f}$",
        "split p, each against the rest": "$p = {:.3f}$ and $p = {:.3f}$".format(
            *(press["comparisons"][f"{k} - ordinary"]["fisher_p"]
              for k in ("lost_if_missed", "won_if_scored"))),
        "trailing p": f"$p = {terms['trailing']['p']:.2f}$",
        "elimination p": f"$p = {terms['elimination']['p']:.2f}$",
        "overall p": f"$p = {press['course_regression']['overall_p']:.2f}$",
        "flag": "{must_score} where a miss loses and {match_point} where a goal wins".format(
            **press["flagged_kicks"]),
        "record": f"{first['record']['wins']} of {first['record']['shootouts']}",
        "record interval": share(first["record"]),
        "by state": share(first["equilibrium"]["pooled"]),
        "by state course": share(first["equilibrium"]["half"]),
        "empty cells": f"{first['states_with_an_empty_cell']} of the {first['states']} cases",
        "kicks per cell": f"{first['kicks_per_cell']:.1f} kicks",
        **{f"regression {k}": share(orders[k]) for k in ("abab", "abba", "catch_up")},
        "regression split abab": f"{split_regression_abab(press):.1%} under ABAB",
        **{f"course {k}": share(course[k]) for k in ("abab", "abba", "catch_up")},
        **{f"kinds {k}": share(kinds[k]) for k in ("abab", "abba", "catch_up")},
        "lambda": rf"\lambda = {fit['lam']:.2f}", "lambda interval": f"{fit['low']:.2f} to {fit['high']:.2f}",
        "lambda bootstrap": "{low:.0f} to {high:.0f}".format(**quantal["bootstrap"]),
        "lambda course": rf"\lambda = {quantal['undamped_best']:.1f}",
        "center under quantal":
            f"{fit['kicker'][1]:.0%} of shots and {fit['keeper'][1]:.0%} of dives",
        "joint p": f"$p = {joint['fit']['fit_p']:.2f}$",
        "joint bootstrap p": f"$p = {joint['bootstrap_p']:.2f}$ by simulation",
        "joint center": "{:.0%} of shots and {:.0%} of dives".format(joint["fit"]["kicker"][1], joint["fit"]["keeper"][1]),
        "joint lambda": rf"\lambda = {joint['fit']['lam']:.0f}",
        "fixed test size": f"{joint['fixed_payoff_test_rejects_a_true_model']:.0%} of the time",
        "center observed": f"{seen['kicker'][1]:.0%} and {seen['keeper'][1]:.0%}",
        "regret mix": mix(robust["course"]["kicker"]), "regret": f"{robust['course']['regret']:.3f}",
        "exact regret mix": mix(robust["exact"]["kicker"]),
        "exact regret": f"{robust['exact']['regret']:.3f}",
        "regret with no error": f"{robust['no_uncertainty']['regret']:.3f}",
    }


if __name__ == "__main__":
    mixes(load("equilibrium"))
    pressure(load("pressure"))
    first_mover(load("first_mover"))
    (RESULTS / "summary.json").write_text(json.dumps(summary(), indent=1, ensure_ascii=False) + "\n")
