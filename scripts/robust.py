"""Minimax regret when each payoff is only known to within its 95% limits."""

from common import load_kicks, save
from penalty.data import cell_counts
from penalty.game import minimax_regret, payoff_matrix, regret_upper_bound, wald_box


def main():
    n, goals = cell_counts(load_kicks())
    payoff = payoff_matrix(n, goals)
    low, high = wald_box(payoff, n)
    result = {"low": low, "high": high}
    for name, (regret, mix) in {
        "course": regret_upper_bound(low, high),
        "exact": minimax_regret(low, high),
        "no_uncertainty": minimax_regret(payoff, payoff),
    }.items():
        result[name] = {"regret": regret, "kicker": mix}
    save("robust", result)


if __name__ == "__main__":
    main()
