import numpy as np
import pytest

from penalty.pressure import NoFiniteFit, design, fit_logit, regression, scoring_rule


def test_against_statsmodels(made_up_kicks):
    sm = pytest.importorskip("statsmodels.api")
    features, goal = design(made_up_kicks), made_up_kicks["goal"].to_numpy()
    theirs = sm.Logit(goal, features).fit(disp=False)
    ours = regression(made_up_kicks)
    assert [t["coefficient"] for t in ours["terms"].values()] == pytest.approx(theirs.params)
    assert [t["p"] for t in ours["terms"].values()] == pytest.approx(theirs.pvalues)
    assert ours["overall_p"] == pytest.approx(theirs.llr_pvalue)


def test_constant_only_fit_is_the_scoring_rate():
    goal = np.array([1, 1, 1, 0])
    beta, _ = fit_logit(np.ones((4, 1)), goal)
    assert 1 / (1 + np.exp(-beta[0])) == pytest.approx(0.75)


def test_scoring_rule_uses_the_right_terms():
    rule = scoring_rule(np.array([0.0, -100, 100, 0]))
    assert rule("A", 0, False, False) == 0.5
    assert rule("A", -1, False, False) < 1e-9 and rule("B", 2, True, False) > 1 - 1e-9


def test_separated_groups_are_refused():
    features = np.array([[1, 1], [1, 1], [1, 0], [1, 0]], dtype=float)
    with pytest.raises(NoFiniteFit):
        fit_logit(features, np.array([1, 1, 1, 0]))
