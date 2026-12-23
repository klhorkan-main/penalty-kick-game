import numpy as np
import pandas as pd
import pytest

from penalty.data import cell_counts, load, resample_shootouts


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
