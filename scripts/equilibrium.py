"""The one-kick game: payoff matrix, equilibrium, and what players did instead."""

import numpy as np
from scipy.stats import chi2_contingency

from common import bootstrap, estimate, load_kicks, save
from penalty.data import cell_counts
from penalty.game import minimax, payoff_matrix


def solve(kicks):
    value, x, y = minimax(payoff_matrix(*cell_counts(kicks)))
    return np.r_[value, x, y]


def equal_rates_p(goals, n):
    return chi2_contingency([goals, n - goals]).pvalue


def main():
    kicks = load_kicks()
    n, goals = cell_counts(kicks)
    draws = bootstrap(kicks, solve)
    point = solve(kicks)
    shots, dives = n.sum(axis=1), n.sum(axis=0)
    payoff = payoff_matrix(n, goals)
    expected = np.outer(shots, dives) / n.sum()
    save("equilibrium", {
        "kicks": int(n.sum()), "shootouts": int(kicks["game"].nunique()),
        "counts": n, "goals": goals, "payoff": payoff,
        "scoring_rate": goals.sum() / n.sum(),
        "value": estimate(point[0], draws[:, 0]),
        "kicker": estimate(point[1:4], draws[:, 1:4]),
        "keeper": estimate(point[4:], draws[:, 4:]),
        "resamples_where_kicker_uses_center": (draws[:, 2] > 1e-9).mean(),
        "resamples_where_keeper_uses_center": (draws[:, 5] > 1e-9).mean(),
        "observed": {
            "kicker": shots / n.sum(), "keeper": dives / n.sum(),
            "scoring_rate_by_shot": goals.sum(axis=1) / shots,
            "equal_rates_by_shot_p": equal_rates_p(goals.sum(axis=1), shots),
            "scoring_rate_by_dive": goals.sum(axis=0) / dives,
            "equal_rates_by_dive_p": equal_rates_p(goals.sum(axis=0), dives),
            "match_rate": np.trace(n) / n.sum(),
            "match_rate_if_independent": np.trace(expected) / n.sum(),
            "independence_p": chi2_contingency(n).pvalue,
        },
    })


if __name__ == "__main__":
    main()
