"""The win probability code, checked against simulation and a full backward induction."""

from functools import lru_cache

import numpy as np
import pytest

from penalty.game import minimax
from penalty.shootout import (
    catch_up, equilibrium_rule, first_team_wins, same, swap,
)


def uneven_rule(kicker, lead, must_score):
    return 0.7 + 0.05 * (kicker == "A") - 0.08 * (lead < 0) + 0.04 * (lead > 0) - 0.1 * must_score


@pytest.mark.parametrize("order", [same, swap, catch_up])
def test_no_advantage_when_every_kick_is_equally_likely_to_score(order):
    assert first_team_wins(lambda *_: 0.737, order) == pytest.approx(0.5)


@pytest.mark.parametrize("order", [same, swap, catch_up])
def test_against_simulation(order):
    rng = np.random.default_rng(0)
    n = 20_000
    wins = sum(_simulate(uneven_rule, order, rng) for _ in range(n))
    assert first_team_wins(uneven_rule, order) == pytest.approx(wins / n, abs=0.012)


def _simulate(rule, order, rng):
    first, lead, round_number = "A", 0, 0
    while round_number < 5 or lead == 0:
        left_after = 4 - round_number
        before = lead
        for kicker in (first, "B" if first == "A" else "A"):
            sign = 1 if kicker == "A" else -1
            must = left_after >= 0 and sign * lead + left_after < 0
            lead += sign * (rng.random() < rule(kicker, sign * lead, must))
        first = order(first, lead - before)
        round_number += 1
    return lead > 0


@pytest.mark.parametrize("seed", range(5))
def test_shortcut_matches_solving_a_linear_program_at_every_score(seed):
    """Matrices this uneven would break the shortcut if a goal could ever hurt."""
    rng = np.random.default_rng(seed)
    matrices = {(k, d): rng.beta(0.3, 0.3, (3, 3)) for k in "AB" for d in range(-2, 3)}

    @lru_cache(None)
    def value(kick, a, b):
        if kick == 10:
            return 0.5 if a == b else float(a > b)
        first = kick % 2 == 0
        lead = a - b if first else b - a
        payoff = matrices["A" if first else "B", int(np.clip(lead, -2, 2))]
        goal = value(kick + 1, a + first, b + (not first))
        miss = value(kick + 1, a, b)
        chance = payoff * goal + (1 - payoff) * miss
        return minimax(chance)[0] if first else -minimax(-chance)[0]

    values = {key: minimax(m)[0] for key, m in matrices.items()}
    rule = lambda k, lead, _m: values[k, max(-2, min(2, lead))]  # noqa: E731
    fast = first_team_wins(rule, level=0.5)
    assert fast == pytest.approx(value(0, 0, 0))


def test_pooled_matrix_gives_one_half(made_up_kicks):
    rule = equilibrium_rule(made_up_kicks, by_state=False)
    assert first_team_wins(rule, level=0.5) == pytest.approx(0.5)
