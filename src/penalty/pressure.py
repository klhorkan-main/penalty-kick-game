"""Does the score, or a deciding kick, change the chance of a goal?"""

import numpy as np
from scipy.special import expit
from scipy.stats import chi2, norm

COURSE_FLAGS = ("elimination",)  # the file's flag: a miss loses or a goal wins


class NoFiniteFit(RuntimeError):
    """A group of kicks all scored or all missed, so its coefficient would be infinite."""


def design(kicks, flags=COURSE_FLAGS):
    """Columns: constant, trailing, leading, then the named flags."""
    lead = kicks["lead"].to_numpy()
    columns = [np.ones(len(kicks)), lead < 0, lead > 0, *(kicks[f].to_numpy() for f in flags)]
    return np.column_stack(columns).astype(float)


def fit_logit(features, outcome, tol=1e-10, max_iter=100):
    """Logistic regression by Newton's method: coefficients and their covariance."""
    beta = np.zeros(features.shape[1])
    for _ in range(max_iter):
        p = expit(features @ beta)
        information = features.T @ (features * (p * (1 - p))[:, None])
        try:
            step = np.linalg.solve(information, features.T @ (outcome - p))
        except np.linalg.LinAlgError as error:
            raise NoFiniteFit("singular information matrix") from error
        beta = beta + step
        if np.abs(step).max() < tol:
            return beta, np.linalg.inv(information)
    raise NoFiniteFit("logistic regression did not converge")


def log_likelihood(features, outcome, beta):
    p = expit(features @ beta)
    return float(np.log(np.where(outcome == 1, p, 1 - p)).sum())


def regression(kicks, flags=COURSE_FLAGS):
    """Coefficients with 95% intervals, and a test that every effect is zero."""
    features, outcome = design(kicks, flags), kicks["goal"].to_numpy()
    beta, covariance = fit_logit(features, outcome)
    se = np.sqrt(np.diag(covariance))
    only_constant = features[:, :1]
    null = log_likelihood(only_constant, outcome, fit_logit(only_constant, outcome)[0])
    statistic = 2 * (log_likelihood(features, outcome, beta) - null)
    return {
        "terms": {
            name: {"coefficient": float(b), "se": float(s), "low": float(b - 1.96 * s),
                   "high": float(b + 1.96 * s), "p": float(2 * norm.sf(abs(b / s)))}
            for name, b, s in zip(("constant", "trailing", "leading", *flags), beta, se)
        },
        "overall_p": float(chi2.sf(statistic, features.shape[1] - 1)),
    }


def scoring_rule(beta):
    """The course scoring rule: its regression, with the flag on only when a miss loses."""

    def rule(_kicker, lead, must_score, _match_point):
        return float(expit(beta @ [1, lead < 0, lead > 0, must_score]))

    return rule
