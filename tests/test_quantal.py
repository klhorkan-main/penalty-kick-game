import numpy as np
import pytest

from penalty import quantal
from penalty.game import minimax


@pytest.mark.parametrize("lam", [0, 1, 5.3, 6.9, 10, 30])
def test_solution_is_an_equilibrium(payoff, lam):
    assert quantal.residual(payoff, lam, *quantal.solve(payoff, lam)) < 1e-8


def test_limits_are_uniform_play_and_minimax(payoff):
    assert quantal.solve(payoff, 0)[0] == pytest.approx([1 / 3] * 3)
    _, x, y = minimax(payoff)
    qx, qy = quantal.solve(payoff, 150)
    assert qx == pytest.approx(x, abs=0.02)
    assert qy == pytest.approx(y, abs=0.02)


def test_solver_refuses_to_return_an_unconverged_answer(payoff):
    with pytest.raises(quantal.NotConverged):
        quantal.solve(payoff, 5, max_iter=3)


def test_course_iteration_fails_where_the_course_fit_landed(payoff):
    assert quantal.residual(payoff, 5.0, *quantal.iterate_undamped(payoff, 5.0)) < 1e-6
    assert quantal.residual(payoff, 7.5, *quantal.iterate_undamped(payoff, 7.5)) > 0.01


def test_fit_on_the_world_cup_counts(payoff, counts):
    fit = quantal.fit(payoff, counts[0])
    assert fit["lam"] == pytest.approx(5.28, abs=0.01)
    assert (fit["low"], fit["high"]) == pytest.approx((3.11, 7.87), abs=0.01)


def test_fit_recovers_a_known_value(payoff):
    x, y = quantal.solve(payoff, 4.0)
    assert quantal.fit(payoff, 1e5 * np.outer(x, y))["lam"] == pytest.approx(4.0, abs=1e-3)


def test_joint_fit_does_not_reject_the_world_cup_counts(counts):
    fit = quantal.fit_joint(*counts, starts=(15.0,))
    assert fit["fit_statistic"] == pytest.approx(7.213, abs=0.01)
    assert fit["fit_p"] == pytest.approx(0.065, abs=0.001)
    assert fit["lam"] == pytest.approx(16.2, abs=0.2)
    assert quantal.residual(fit["payoff"], fit["lam"], fit["kicker"], fit["keeper"]) < 1e-6


def test_joint_fit_is_exact_on_data_from_the_model(payoff):
    x, y = quantal.solve(payoff, 6.0)
    n = 1e4 * np.outer(x, y)
    fit = quantal.fit_joint(n, n * payoff, starts=(5.0,))
    assert fit["fit_statistic"] == pytest.approx(0, abs=0.01)
    assert fit["lam"] == pytest.approx(6.0, abs=0.05)
