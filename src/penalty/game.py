"""One penalty kick as a zero-sum game, and a version that allows for estimation error.

Rows are the kicker's direction, columns the keeper's, entries the chance of a goal.
"""

import numpy as np
from scipy.optimize import linprog


def payoff_matrix(n, goals, alpha=0.5):
    """Scoring rate per cell, pulled slightly toward 1/2 so sparse cells avoid 0 and 1."""
    return (goals + alpha) / (n + 2 * alpha)


def _solve(cost, upper, bound):
    """Minimize over a mixed strategy plus one free variable."""
    size = len(cost) - 1
    result = linprog(cost, A_ub=upper, b_ub=bound, A_eq=[[1.0] * size + [0.0]], b_eq=[1.0],
                     bounds=[(0, None)] * size + [(None, None)], method="highs")
    if not result.success:
        raise RuntimeError(f"linear program failed: {result.message}")
    return result


def minimax(payoff):
    """Equilibrium (value, kicker mix, keeper mix) of a zero-sum game."""
    payoff = np.asarray(payoff, dtype=float)
    rows, columns = payoff.shape
    upper = np.column_stack([-payoff.T, np.ones(columns)])
    result = _solve(np.r_[np.zeros(rows), -1.0], upper, np.zeros(columns))
    keeper = -result.ineqlin.marginals  # the dual solution is the keeper's mix
    return float(result.x[-1]), result.x[:-1], keeper / keeper.sum()


def wald_box(payoff, n, z=1.96):
    """Normal-approximation 95% limits for each cell, cut off at 0 and 1."""
    half = np.minimum(z * np.sqrt(payoff * (1 - payoff) / n), 0.5)
    return np.clip(payoff - half, 0, 1), np.clip(payoff + half, 0, 1)


def regret_upper_bound(low, high):
    """The course version: compare the best cell at its upper limit with the mix at its lower.

    The same cell can sit at both limits at once, so this overstates the true regret.
    """
    columns = low.shape[1]
    upper = np.column_stack([-low.T, -np.ones(columns)])
    result = _solve(np.r_[np.zeros(len(low)), 1.0], upper, -high.max(axis=0))
    return float(result.x[-1]), result.x[:-1]


def minimax_regret(low, high):
    """Mix with the smallest worst-case regret when each cell lies between two limits.

    Against keeper direction j, regret is largest when the kicker's best reply i is at its
    upper limit and every other cell in the column is at its lower limit.
    """
    rows, columns = low.shape
    upper, bound = [], []
    for j in range(columns):
        for i in range(rows):
            played = low[:, j].copy()
            played[i] = high[i, j]
            upper.append(np.r_[-played, -1.0])
            bound.append(-high[i, j])
    result = _solve(np.r_[np.zeros(rows), 1.0], np.array(upper), np.array(bound))
    return float(result.x[-1]), result.x[:-1]
