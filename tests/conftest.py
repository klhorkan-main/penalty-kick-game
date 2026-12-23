from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from penalty.data import load

CSV = Path(__file__).resolve().parents[1] / "data" / "WorldCupShootouts.csv"

# Kicks and goals per cell in the World Cup file. Rows: shot L, C, R. Columns: keeper L, C, R.
COUNTS = np.array([[72, 13, 42], [24, 8, 25], [33, 15, 47]], dtype=float)
GOALS = np.array([[40, 11, 37], [18, 2, 14], [32, 14, 27]], dtype=float)


@pytest.fixture
def counts():
    return COUNTS.copy(), GOALS.copy()


@pytest.fixture
def payoff():
    return (GOALS + 0.5) / (COUNTS + 1)


@pytest.fixture
def made_up_file(tmp_path):
    """Forty invented shootouts of ten kicks, in the layout of the real file."""
    rng = np.random.default_rng(1)
    rows = [
        {"Game_id": g, "Team": "XY"[k % 2], "Zone": rng.integers(1, 10), "Foot": "R",
         "Keeper": rng.choice(["L", "C", "R"], p=[0.45, 0.1, 0.45]), "OnTarget": 1,
         "Goal": int(rng.random() < 0.7), "Penalty_Number": k + 1, "Elimination": int(k > 7)}
        for g in range(1, 41) for k in range(10)
    ]
    path = tmp_path / "kicks.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


@pytest.fixture
def made_up_kicks(made_up_file):
    return load(made_up_file)


@pytest.fixture(scope="session")
def world_cup():
    if not CSV.exists():
        pytest.skip("data/WorldCupShootouts.csv is not here; see data/README.md")
    return load(CSV)
