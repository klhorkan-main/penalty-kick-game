"""Quantal response equilibrium: players favor better actions but make mistakes.

Each player picks an action with probability proportional to exp(lam * payoff). At lam = 0
play is uniform; as lam grows it approaches the minimax mix. In a zero-sum game the
equilibrium is unique for every lam, because it is the saddle point of a strictly
concave-convex function (the payoff plus an entropy term for each player).
"""

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import softmax
from scipy.stats import chi2


class NotConverged(RuntimeError):
    pass


def respond(payoff, lam, x, y):
    return softmax(lam * payoff @ y), softmax(-lam * x @ payoff)


def residual(payoff, lam, x, y):
    """How far (x, y) is from being an equilibrium."""
    new_x, new_y = respond(payoff, lam, x, y)
    return max(np.abs(new_x - x).max(), np.abs(new_y - y).max())


def solve(payoff, lam, tol=1e-10, max_iter=50_000):
    """Damped fixed-point iteration. Raises NotConverged instead of returning a bad answer.

    Near the equilibrium, full steps circle it with a radius that is multiplied by some
    w <= lam * |P| / 2 each time, where |P| is the spectral norm of the payoff matrix with row
    and column means removed. They diverge once w > 1. A step of 1 / (1 + w^2) always shrinks it.
    """
    centered = payoff - payoff.mean(axis=0) - payoff.mean(axis=1, keepdims=True) + payoff.mean()
    step = 1 / (1 + (lam * np.linalg.norm(centered, 2) / 2) ** 2)
    x = y = np.full(3, 1 / 3)
    for _ in range(max_iter):
        new_x, new_y = respond(payoff, lam, x, y)
        if max(np.abs(new_x - x).max(), np.abs(new_y - y).max()) < tol:
            return new_x, new_y
        x, y = x + step * (new_x - x), y + step * (new_y - y)
    raise NotConverged(f"no equilibrium found at lam = {lam:.3f}")


def iterate_undamped(payoff, lam, n_iter=2000):
    """The course version: full steps, with whatever is left at the end returned."""
    x = y = np.full(3, 1 / 3)
    for _ in range(n_iter):
        x, y = respond(payoff, lam, x, y)
    return x, y


def log_likelihood(n, x, y):
    """Log-likelihood of the observed directions if the two players choose independently."""
    return float(n.sum(axis=1) @ np.log(x) + n.sum(axis=0) @ np.log(y))


def fit(payoff, n, upper=30.0, interval=True):
    """Maximum likelihood lam, its 95% likelihood interval and a test of fit.

    With interval=False only lam is returned, and a value near `upper` means "at least upper".
    """

    def loss(lam):
        return -log_likelihood(n, *solve(payoff, lam))

    best = minimize_scalar(loss, bounds=(0, upper), method="bounded", options={"xatol": 1e-6})
    if not interval:
        return {"lam": float(best.x)}
    if best.x > upper - 0.01:
        raise RuntimeError(f"lam is at its upper limit ({upper})")
    cut = best.fun + chi2.ppf(0.95, 1) / 2
    low = brentq(lambda v: loss(v) - cut, 0, best.x) if loss(0) > cut else 0.0
    high = brentq(lambda v: loss(v) - cut, best.x, upper) if loss(upper) > cut else float("inf")
    x, y = solve(payoff, best.x)

    # Compare with the best any pair of independent mixes could do: 4 free numbers against 1.
    free = log_likelihood(n, n.sum(axis=1) / n.sum(), n.sum(axis=0) / n.sum())
    gap = 2 * (free + best.fun)
    return {
        "lam": float(best.x), "low": float(low), "high": float(high),
        "kicker": x, "keeper": y, "log_likelihood": -float(best.fun),
        "fit_statistic": float(gap), "fit_p": float(chi2.sf(gap, 3)),
    }
