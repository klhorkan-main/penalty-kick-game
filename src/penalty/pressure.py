"""Does the score, or a must-score kick, change the chance of a goal?"""

import numpy as np
from scipy.special import expit
from scipy.stats import chi2, norm

TERMS = ("constant", "trailing", "leading", "elimination")


def design(kicks):
    lead = kicks["lead"].to_numpy()
    return np.column_stack(
        [np.ones(len(kicks)), lead < 0, lead > 0, kicks["elimination"].to_numpy()]
    ).astype(float)


def fit_logit(features, outcome, tol=1e-10, max_iter=100):
    """Logistic regression by Newton's method: coefficients and their covariance."""
    beta = np.zeros(features.shape[1])
    for _ in range(max_iter):
        p = expit(features @ beta)
        information = features.T @ (features * (p * (1 - p))[:, None])
        step = np.linalg.solve(information, features.T @ (outcome - p))
        beta = beta + step
        if np.abs(step).max() < tol:
            return beta, np.linalg.inv(information)
    raise RuntimeError("logistic regression did not converge")


def log_likelihood(features, outcome, beta):
    p = expit(features @ beta)
    return float(np.log(np.where(outcome == 1, p, 1 - p)).sum())


def regression(kicks):
    """Coefficients with 95% intervals, and a test that all three effects are zero."""
    features, outcome = design(kicks), kicks["goal"].to_numpy()
    beta, covariance = fit_logit(features, outcome)
    se = np.sqrt(np.diag(covariance))
    only_constant = features[:, :1]
    null = log_likelihood(only_constant, outcome, fit_logit(only_constant, outcome)[0])
    statistic = 2 * (log_likelihood(features, outcome, beta) - null)
    return {
        "terms": {
            name: {"coefficient": float(b), "se": float(s), "low": float(b - 1.96 * s),
                   "high": float(b + 1.96 * s), "p": float(2 * norm.sf(abs(b / s)))}
            for name, b, s in zip(TERMS, beta, se)
        },
        "overall_p": float(chi2.sf(statistic, len(TERMS) - 1)),
    }


def scoring_rule(beta):
    """Chance of a goal as a function of kicker, lead and whether a miss loses."""

    def rule(_kicker, lead, must_score):
        return float(expit(beta @ [1, lead < 0, lead > 0, must_score]))

    return rule
