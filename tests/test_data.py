import warnings

import numpy as np
import pandas as pd
import pytest

from penalty.data import cell_counts, interval, load, resample_shootouts


def write(tmp_path, **changes):
    frame = pd.DataFrame({
        "Game_id": [1] * 4, "Team": list("PQPQ"), "Zone": [1, 5, 9, 4],
        "Keeper": ["L", "R", "C", "L"], "Goal": [1, 0, 1, 1],
        "Penalty_Number": [1, 2, 3, 4], "Elimination": [0, 0, 0, 0],
    }).assign(**changes)
    path = tmp_path / "kicks.csv"
    frame.to_csv(path, index=False)
    return path


def test_directions_and_score_before_each_kick(tmp_path):
    kicks = load(write(tmp_path))
    assert kicks["shot"].tolist() == [0, 1, 2, 0]
    assert kicks["keep"].tolist() == [0, 2, 1, 0]
    assert kicks["first"].tolist() == [True, False, True, False]
    assert kicks["lead"].tolist() == [0, -1, 1, -2]


def test_must_score_and_match_point(tmp_path):
    goal = [1, 1, 1, 0, 1, 1, 1, 1, 1]
    kicks = load(write_rows(tmp_path, goal))
    # Kick 8: the second team trails 2-4 with one kick left after this, so a miss loses.
    assert kicks["must_score"].tolist() == [0] * 7 + [1, 0]
    # Kick 9: the first team leads 4-3 and the other side has one kick left, so a goal wins.
    assert kicks["match_point"].tolist() == [0] * 8 + [1]


def test_deciding_kicks_in_the_last_round_and_sudden_death(tmp_path):
    kicks = load(write_rows(tmp_path, [1] * 9 + [1, 1, 0]))
    assert kicks["must_score"].tolist() == [0] * 9 + [1, 0, 1]
    assert kicks["match_point"].tolist() == [0] * 12
    kicks = load(write_rows(tmp_path, [1] * 8 + [0, 1]))
    assert kicks["match_point"].tolist() == [0] * 9 + [1]


def write_rows(tmp_path, goal):
    path = tmp_path / "rows.csv"
    pd.DataFrame({
        "Game_id": 1, "Team": ["PQ"[k % 2] for k in range(len(goal))], "Zone": 1, "Keeper": "L",
        "Goal": goal, "Penalty_Number": range(1, len(goal) + 1), "Elimination": 0,
    }).to_csv(path, index=False)
    return path


def test_kicks_are_put_in_order(tmp_path):
    kicks = load(write(tmp_path, Penalty_Number=[4, 3, 2, 1], Team=list("QPQP")))
    assert kicks["goal"].tolist() == [1, 1, 0, 1]
    assert kicks["lead"].tolist() == [0, -1, 0, 0]


@pytest.mark.parametrize("changes", [{"Zone": 10}, {"Keeper": "X"}, {"Goal": 2}, {"Team": "P"}])
def test_bad_values_are_refused(tmp_path, changes):
    with pytest.raises(ValueError):
        load(write(tmp_path, **changes))


def test_cell_counts(tmp_path):
    n, goals = cell_counts(load(write(tmp_path)))
    assert n.sum() == 4 and goals.sum() == 3
    assert n[0, 0] == 2 and goals[1, 2] == 0


def test_resampling_keeps_shootouts_whole(made_up_kicks):
    sample = resample_shootouts(made_up_kicks, np.random.default_rng(0))
    assert (sample.groupby("game").size() % 10 == 0).all()
    assert len(sample) == len(made_up_kicks)


def test_a_kick_after_the_shootout_is_decided_is_reported(tmp_path):
    decided = [1, 0] * 3  # 3-0 with two kicks left each
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load(write_rows(tmp_path, decided))
    with pytest.warns(UserWarning, match="not decided by exactly their last kick"):
        load(write_rows(tmp_path, decided + [1, 0]))
    with pytest.warns(UserWarning):
        load(write_rows(tmp_path, [1] * 10))  # level, so it can't have ended


def test_interval_is_the_middle_95_percent_and_skips_missing_rows():
    draws = np.append(np.arange(1001.0), np.nan)
    assert interval(draws) == pytest.approx([25, 975])
