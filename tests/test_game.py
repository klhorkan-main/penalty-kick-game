import numpy as np
import pytest

from penalty.game import minimax, minimax_regret, payoff_matrix, regret_upper_bound, wald_box


def test_matching_pennies():
    value, x, y = minimax([[1, 0], [0, 1]])
    assert value == pytest.approx(0.5)
    assert x == pytest.approx([0.5, 0.5])
    assert y == pytest.approx([0.5, 0.5])


@pytest.mark.parametrize("seed", range(20))
def test_neither_player_can_gain_by_deviating(seed):
    payoff = np.random.default_rng(seed).normal(size=(3, 3))  # negative values included
    value, x, y = minimax(payoff)
    assert (payoff @ y).max() == pytest.approx(value)
    assert (x @ payoff).min() == pytest.approx(value)


def test_course_numbers(counts):
    n, goals = counts
    payoff = payoff_matrix(n, goals)
    assert n.sum() == 279
    value, x, y = minimax(payoff)
    assert value == pytest.approx(0.737, abs=5e-4)
    assert x == pytest.approx([0.547, 0, 0.453], abs=5e-4)
    assert y == pytest.approx([0.427, 0, 0.573], abs=5e-4)
    regret, mix = regret_upper_bound(*wald_box(payoff, n))
    assert regret == pytest.approx(0.357, abs=5e-4)
    assert mix == pytest.approx([0.544, 0, 0.456], abs=5e-4)


def test_minimax_regret_against_random_matrices_in_the_box(payoff, counts):
    low, high = wald_box(payoff, counts[0])
    regret, x = minimax_regret(low, high)
    rng = np.random.default_rng(0)
    corners = np.where(rng.random((50_000, 3, 3)) < 0.5, low, high)
    actual = (corners.max(axis=1) - np.einsum("i,sij->sj", x, corners)).max(axis=1)
    assert actual.max() <= regret + 1e-9
    assert actual.max() == pytest.approx(regret, abs=1e-6)  # the worst case is a corner
    assert regret < regret_upper_bound(low, high)[0]


def test_regret_without_uncertainty_is_the_same_both_ways(payoff):
    assert minimax_regret(payoff, payoff)[0] == pytest.approx(regret_upper_bound(payoff, payoff)[0])
