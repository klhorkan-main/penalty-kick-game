"""How often does the team that kicks first win? Several answers, each with its uncertainty.

Names ending in _course reproduce the course version, including its mistakes.
"""

import numpy as np
from scipy.stats import binomtest

from common import bootstrap, estimate, load_kicks, save
from penalty.data import cell_counts
from penalty.pressure import design, fit_logit, scoring_rule
from penalty.shootout import (
    catch_up, catch_up_course, equilibrium_rule, first_team_wins, kick_type_rule, same,
    sudden_death, swap,
)

ORDERS = {"abab": same, "abba": swap, "catch_up": catch_up}


def equilibrium(kicks, prior="pooled", by_state=True):
    """A level score after ten kicks counts as half a win."""
    rule = equilibrium_rule(kicks, prior=prior, by_state=by_state)
    return first_team_wins(rule, level=0.5)


def from_regression(kicks):
    rule = scoring_rule(fit_logit(design(kicks), kicks["goal"].to_numpy())[0])
    return {name: first_team_wins(rule, order) for name, order in ORDERS.items()}


def from_regression_course(kicks):
    """No deciding kicks in sudden death, and ABBA with A first in every sudden-death round."""
    rule = scoring_rule(fit_logit(design(kicks), kicks["goal"].to_numpy())[0])
    level = sudden_death(rule, same, deciding=False)
    return {
        "abab": first_team_wins(rule, same, level=level),
        "abba": first_team_wins(rule, swap, level=level["A"]),
        "catch_up": first_team_wins(rule, catch_up_course, level=level),
    }


def from_kick_types(kicks):
    """Separate rates for must-score, match-point and other kicks."""
    rule = kick_type_rule(kicks)
    return {name: first_team_wins(rule, order) for name, order in ORDERS.items()}


def with_intervals(kicks, model):
    point = model(kicks)
    draws = bootstrap(kicks, lambda sample: list(model(sample).values()))
    result = {name: estimate(point[name], column) for name, column in zip(point, draws.T)}
    return result | {"resamples_dropped": int(np.isnan(draws[:, 0]).sum())}


def record(kicks):
    """Shootouts won by the team that kicked first, with an exact binomial interval."""
    margin = kicks["goal"].where(kicks["first"], -kicks["goal"]).groupby(kicks["game"]).sum()
    if (margin == 0).any():
        raise ValueError(f"no winner in shootouts {list(margin.index[margin == 0])}")
    test = binomtest(int((margin > 0).sum()), len(margin))
    limits = test.proportion_ci()
    return {"wins": test.k, "shootouts": test.n, "estimate": test.statistic,
            "low": limits.low, "high": limits.high, "p": test.pvalue}


def main():
    kicks = load_kicks()
    early = kicks[kicks["kick"] <= 10]
    states = [g for _, g in early.groupby([early["first"], early["lead"].clip(-2, 2)])]
    save("first_mover", {
        "record": record(kicks),
        "equilibrium": {
            prior: estimate(equilibrium(kicks, prior),
                            bootstrap(kicks, lambda s, p=prior: equilibrium(s, p)))
            for prior in ("pooled", "half")
        },
        "equilibrium_one_matrix": equilibrium(kicks, by_state=False),
        "states": len(states),
        "states_with_an_empty_cell": sum(bool((cell_counts(g)[0] == 0).any()) for g in states),
        "kicks_per_cell": len(early) / (9 * len(states)),
        "regression": with_intervals(kicks, from_regression),
        "regression_course": with_intervals(kicks, from_regression_course),
        "kick_types": with_intervals(kicks, from_kick_types),
    })


if __name__ == "__main__":
    main()
