"""Win probability of the team that kicks first (A), by backward induction.

A scoring rule gives the chance of a goal from (kicker, lead, must_score, match_point).
lead is the kicking team's lead, must_score says that a miss loses the shootout, and
match_point says that a goal wins it.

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
    """Brams and Ismail's rule: swap, unless the first kicker missed and the second scored."""
    behind = "A" if result < 0 else "B"
    return other(first) if result == 0 else behind


def catch_up_course(first, result):
    """The course version, which kept the order after a level round."""
    return first if result == 0 else catch_up(first, result)


def other(team):
    return "B" if team == "A" else "A"


def sudden_death(rule, next_first, deciding=True):
    """A's chance of winning sudden death, for each team going first.

    The second kick of a pair always decides something: a miss loses if the first went in, and
    a goal wins if it did not. The course version (deciding=False) left this out.
    """
    stay, wins = np.eye(2), np.zeros(2)
    for row, first in enumerate("AB"):
        p = rule(first, 0, False, False)
        reply_down = rule(other(first), -1, deciding, False)
        reply_level = rule(other(first), 0, False, deciding)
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
        own, own_left = sign * lead, ROUNDS - round_number - 1  # kicks left after this one
        other_left = own_left + (first_scored is None)
        p = rule(kicker, own, own + own_left < 0, own + 1 > other_left)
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


def equilibrium_rule(kicks, max_kick=2 * ROUNDS, by_state=True, prior="pooled"):
    """Scoring rule from the equilibrium of each state's own payoff matrix.

    States are the kicking team (first or second) and its lead, capped at two either way.
    With by_state=False every state uses the matrix pooled over all kicks.

    Most states have empty cells, so the prior matters. prior="pooled" adds one kick to each
    cell at that cell's pooled scoring rate. prior="half" is the course version, which adds one
    kick at a rate of 1/2 and so pulls sparse states well below the usual scoring rate.
    """
    kicks = kicks[kicks["kick"] <= max_kick]
    matrix = payoff_matrix(*cell_counts(kicks))
    pooled = minimax(matrix)[0]
    center = {"pooled": matrix, "half": 0.5}[prior]
    values = {}
    if by_state:
        state = [kicks["first"].map({True: "A", False: "B"}), kicks["lead"].clip(-2, 2)]
        for key, group in kicks.groupby(state):
            n, goals = cell_counts(group)
            values[key] = minimax((goals + center) / (n + 1))[0]

    def rule(kicker, lead, _must_score, _match_point):
        return values.get((kicker, max(-2, min(2, lead))), pooled)

    rule.states = values
    return rule


def kick_type_rule(kicks, alpha=0.5):
    """Scoring rule with one rate each for must-score, match-point and all other kicks."""
    masks = [kicks["must_score"] == 1, kicks["match_point"] == 1]
    masks.append(~(masks[0] | masks[1]))
    goal = kicks["goal"]
    must, match, ordinary = ((goal[m].sum() + alpha) / (m.sum() + 2 * alpha) for m in masks)

    def rule(_kicker, _lead, must_score, match_point):
        return must if must_score else match if match_point else ordinary

    return rule
