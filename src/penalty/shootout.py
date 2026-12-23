"""Win probability of the team that kicks first (A), by backward induction.

A scoring rule gives the chance of a goal from (kicker, lead, must_score), where lead is
the kicking team's lead and must_score says that a miss loses the shootout.

The stage game needs no new linear program at each score. With V_goal and V_miss the
kicker's chances of winning after a goal and a miss, the payoff matrix at that score is
V_miss + (V_goal - V_miss) * P, so if a goal helps, its equilibrium mixes are those of P and
its value uses the equilibrium scoring probability of P.

A goal always helps (or changes nothing) when the kicking order is fixed. Take two shootouts
at the same kick whose leads differ by one, with independent outcomes. One kick moves each
lead by at most one, in the same direction, so the leads must be equal before they can cross,
and from then on the two can be run together. The one that started ahead never ends behind.
"""

from functools import lru_cache

import numpy as np

from penalty.data import cell_counts
from penalty.game import minimax, payoff_matrix

ROUNDS = 5


def same(first, _result):
    return first


def swap(first, _result):
    return other(first)


def catch_up(first, result):
    """The team that did worse in the last round goes first; a level round changes nothing."""
    return first if result == 0 else ("A" if result < 0 else "B")


def other(team):
    return "B" if team == "A" else "A"


def sudden_death(rule, next_first):
    """A's chance of winning sudden death, for each team going first.

    must_score is left False here, as in the course version.
    """
    stay, wins = np.eye(2), np.zeros(2)
    for row, first in enumerate("AB"):
        p = rule(first, 0, False)
        reply_down, reply_level = rule(other(first), -1, False), rule(other(first), 0, False)
        first_wins, second_wins = p * (1 - reply_down), (1 - p) * reply_level
        wins[row] = first_wins if first == "A" else second_wins
        stay[row, "AB".index(next_first(first, 0))] -= 1 - first_wins - second_wins
    return dict(zip("AB", np.linalg.solve(stay, wins)))


def first_team_wins(rule, next_first=same, level=None):
    """A's chance of winning when A kicks first in round one.

    `level` gives A's chance if the score is level after five rounds: a number, or a dict by
    the team due to kick first. By default sudden death is played out under the same order.
    """
    if level is None:
        level = sudden_death(rule, next_first)
    if not isinstance(level, dict):
        level = {"A": level, "B": level}

    @lru_cache(None)
    def value(round_number, first, lead, first_scored):
        """first_scored is None before the round's first kick, then 0 or 1. lead is A's."""
        if round_number == ROUNDS:
            return level[first] if lead == 0 else float(lead > 0)
        kicker = first if first_scored is None else other(first)
        sign = 1 if kicker == "A" else -1
        kicks_left_after = ROUNDS - round_number - 1
        p = rule(kicker, sign * lead, sign * lead + kicks_left_after < 0)
        outcomes = []
        for scored in (1, 0):
            if first_scored is None:
                outcomes.append(value(round_number, first, lead + sign * scored, scored))
            else:
                result = (first_scored - scored) * (1 if first == "A" else -1)
                following = next_first(first, result)
                outcomes.append(value(round_number + 1, following, lead + sign * scored, None))
        return p * outcomes[0] + (1 - p) * outcomes[1]

    return float(value(0, "A", 0, None))


def equilibrium_rule(kicks, max_kick=2 * ROUNDS, by_state=True):
    """Scoring rule from the equilibrium of each state's own payoff matrix.

    States are the kicking team (first or second) and its lead, capped at two either way.
    With by_state=False every state uses the matrix pooled over all kicks.
    """
    kicks = kicks[kicks["kick"] <= max_kick]
    pooled = minimax(payoff_matrix(*cell_counts(kicks)))[0]
    values = {}
    if by_state:
        state = [kicks["first"].map({True: "A", False: "B"}), kicks["lead"].clip(-2, 2)]
        for key, group in kicks.groupby(state):
            values[key] = minimax(payoff_matrix(*cell_counts(group)))[0]

    def rule(kicker, lead, _must_score):
        return values.get((kicker, max(-2, min(2, lead))), pooled)

    rule.states = values
    return rule
