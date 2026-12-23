"""Quantal response fit, and where the course version's iteration stops converging."""

import numpy as np

from common import bootstrap, estimate, load_kicks, save
from penalty import quantal
from penalty.data import cell_counts
from penalty.game import payoff_matrix

GRID = np.round(np.arange(0, 10.001, 0.1), 1)


def main():
    kicks = load_kicks()
    n, goals = cell_counts(kicks)
    payoff = payoff_matrix(n, goals)
    fit = quantal.fit(payoff, n)

    def refit(sample):
        n, goals = cell_counts(sample)
        return quantal.fit(payoff_matrix(n, goals), n, interval=False)["lam"]

    curve, undamped = [], []
    for lam in GRID:
        curve.append(quantal.log_likelihood(n, *quantal.solve(payoff, lam)))
        x, y = quantal.iterate_undamped(payoff, lam)
        undamped.append({"log_likelihood": quantal.log_likelihood(n, x, y),
                         "residual": quantal.residual(payoff, lam, x, y)})
    failed = [lam for lam, u in zip(GRID, undamped) if u["residual"] > 1e-6]
    save("quantal_response", {
        "fit": fit,
        "bootstrap": estimate(fit["lam"], bootstrap(kicks, refit)),
        "grid": GRID, "log_likelihood": curve, "undamped": undamped,
        "undamped_fails_from": min(failed),
        "undamped_best": GRID[np.argmax([u["log_likelihood"] for u in undamped])],
    })


if __name__ == "__main__":
    main()
