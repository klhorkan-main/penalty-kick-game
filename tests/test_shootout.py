"""The win probability code, checked against simulation and a full backward induction."""

from functools import lru_cache

import numpy as np
import pytest

from penalty.game import minimax
from penalty.shootout import (
    catch_up, equilibrium_rule, first_team_wins, kick_type_rule, same, sudden_death, swap,
)


@pytest.mark.parametrize("order, expected", [(same, "AAAAA"), (swap, "ABABA"), (catch_up, "ABBAA")])
def test_who_goes_first_each_round(order, expected):
    """After a level round, one that A wins, and two that B wins."""
    results = [0, 1, -1, -1]
    firsts = ["A"]
    for result in results:
        firsts.append(order(firsts[-1], result))
    assert "".join(firsts) == expected


def uneven_rule(kicker, lead, must_score, match_point):
    base = 0.7 + 0.05 * (kicker == "A") - 0.08 * (lead < 0) + 0.04 * (lead > 0)
    return base - 0.2 * must_score + 0.2 * match_point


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
        left_after = max(4 - round_number, 0)
        before = lead
        for turn, kicker in enumerate((first, "B" if first == "A" else "A")):
            sign = 1 if kicker == "A" else -1
            must = sign * lead + left_after < 0
            match = sign * lead + 1 > left_after + (turn == 0)
            lead += sign * (rng.random() < rule(kicker, sign * lead, must, match))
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
    rule = lambda k, lead, *_: values[k, max(-2, min(2, lead))]  # noqa: E731
    fast = first_team_wins(rule, level=0.5)
    assert fast == pytest.approx(value(0, 0, 0))


def test_pooled_matrix_gives_one_half(made_up_kicks):
    rule = equilibrium_rule(made_up_kicks, by_state=False)
    assert first_team_wins(rule, level=0.5) == pytest.approx(0.5)


def test_kick_type_rates(made_up_kicks):
    kicks = made_up_kicks.assign(must_score=0, match_point=0, goal=1)
    kicks.loc[:9, "must_score"] = 1
    kicks.loc[:9, "goal"] = 0
    rule = kick_type_rule(kicks)
    assert rule("A", 0, True, False) == pytest.approx(0.5 / 11)
    assert rule("B", 0, False, True) == 0.5  # no such kicks, so only the prior
    assert rule("A", 0, False, False) == pytest.approx(390.5 / 391)


@pytest.mark.parametrize("must, match", [(0.4, 0.95), (0.9, 0.5)])
def test_sudden_death_closed_form(must, match):
    """A pair is won by the first team with p(1 - must) and by the second with (1 - p) match."""
    p = 0.7
    a, b = p * (1 - must), (1 - p) * match

    def rule(_kicker, _lead, must_score, match_point):
        return must if must_score else match if match_point else p

    assert sudden_death(rule, same)["A"] == pytest.approx(a / (a + b))
    assert sudden_death(rule, same)["B"] == pytest.approx(b / (a + b))
