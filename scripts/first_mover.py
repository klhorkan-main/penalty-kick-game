"""How often does the team that kicks first win? Four answers, each with its uncertainty."""

from scipy.stats import binomtest

from common import bootstrap, estimate, load_kicks, save
from penalty.pressure import design, fit_logit, scoring_rule
from penalty.shootout import catch_up, equilibrium_rule, first_team_wins, same, sudden_death, swap


def equilibrium(kicks, by_state=True):
    """The course version counts a level score after ten kicks as half a win."""
    return first_team_wins(equilibrium_rule(kicks, by_state=by_state), level=0.5)


def regression_orders(kicks):
    rule = scoring_rule(fit_logit(design(kicks), kicks["goal"].to_numpy())[0])
    abab = first_team_wins(rule, same)
    # The course version of ABBA goes back to A first in every sudden-death round.
    abba_course = first_team_wins(rule, swap, level=sudden_death(rule, same)["A"])
    return [abab, abba_course, first_team_wins(rule, swap), first_team_wins(rule, catch_up)]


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
    states = equilibrium_rule(kicks).states
    orders = regression_orders(kicks)
    draws = bootstrap(kicks, regression_orders)
    names = ["abab", "abba_course", "abba", "catch_up"]
    save("first_mover", {
        "record": record(kicks),
        "equilibrium_by_state": estimate(equilibrium(kicks), bootstrap(kicks, equilibrium)),
        "equilibrium_pooled": equilibrium(kicks, by_state=False),
        "kicks_per_cell": len(early) / (9 * len(states)),
        "state_scoring": {f"{k} {lead:+d}": v for (k, lead), v in states.items()},
        "regression": {n: estimate(o, d) for n, o, d in zip(names, orders, draws.T)},
        "abab_minus_abba": estimate(orders[0] - orders[2], draws[:, 0] - draws[:, 2]),
    })


if __name__ == "__main__":
    main()
