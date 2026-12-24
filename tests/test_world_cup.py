"""Course numbers that need the data file. Skipped when it is not there."""

import pytest

from penalty.data import cell_counts
from penalty.pressure import regression, scoring_rule, design, fit_logit
from penalty.shootout import (
    catch_up_course, equilibrium_rule, first_team_wins, same, sudden_death, swap,
)

from conftest import COUNTS, GOALS


def test_counts(world_cup):
    n, goals = cell_counts(world_cup)
    assert (n == COUNTS).all() and (goals == GOALS).all()
    assert world_cup["game"].nunique() == 30


def test_pressure_regression(world_cup):
    result = regression(world_cup)
    p = {name: term["p"] for name, term in result["terms"].items()}
    assert p["trailing"] == pytest.approx(0.567, abs=1e-3)
    assert p["elimination"] == pytest.approx(0.658, abs=1e-3)
    assert result["overall_p"] == pytest.approx(0.8805, abs=1e-4)


def test_first_mover(world_cup):
    assert first_team_wins(equilibrium_rule(world_cup, prior="half"), level=0.5) == pytest.approx(
        0.465, abs=5e-4)
    rule = scoring_rule(fit_logit(design(world_cup), world_cup["goal"].to_numpy())[0])
    level = sudden_death(rule, same, deciding=False)
    abba = first_team_wins(rule, swap, level=level["A"])
    assert first_team_wins(rule, same, level=level) == pytest.approx(0.536, abs=5e-4)
    assert abba == pytest.approx(0.516, abs=5e-4)
    assert first_team_wins(rule, catch_up_course, level=level) == pytest.approx(0.521, abs=5e-4)
