"""Is the quantal response model rejected once the payoffs are allowed to be uncertain?

Uses only the published 3 by 3 counts in results/equilibrium.json, so it runs without the data
file.
"""

import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one thread per worker; must precede NumPy
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

from common import RESULTS  # noqa: E402
from penalty import quantal  # noqa: E402
from penalty.game import payoff_matrix  # noqa: E402

DRAWS = 200


def simulate(args):
    """Draw kicks from the joint fit, then run both tests on them."""
    seed, total, x, y, payoff = args
    rng = np.random.default_rng([7, seed])
    n = rng.multinomial(total, np.outer(x, y).ravel()).reshape(3, 3).astype(float)
    goals = rng.binomial(n.astype(int), payoff).astype(float)
    try:
        rejected = quantal.fit(payoff_matrix(n, goals), n)["fit_p"] < 0.05
    except (RuntimeError, ValueError):  # no interval for lam: counted as not rejected
        rejected = None
    return quantal.fit_joint(n, goals, starts=(15.0,))["fit_statistic"], rejected


def main():
    table = json.loads((RESULTS / "equilibrium.json").read_text())
    n, goals = np.array(table["counts"]), np.array(table["goals"])
    fit = quantal.fit_joint(n, goals)
    jobs = [(s, int(n.sum()), fit["kicker"], fit["keeper"], fit["payoff"]) for s in range(DRAWS)]
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 4)) as pool:
        draws = list(pool.map(simulate, jobs))
    joint = np.array([d[0] for d in draws])
    result = {
        "fit": {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in fit.items()},
        "bootstrap_p": float((1 + (joint >= fit["fit_statistic"]).sum()) / (1 + DRAWS)),
        "draws": DRAWS,
        "fixed_payoff_test_rejects_a_true_model": sum(bool(d[1]) for d in draws) / DRAWS,
        "fixed_payoff_fits_failed": sum(d[1] is None for d in draws),
    }
    (RESULTS / "quantal_joint.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
