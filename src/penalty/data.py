"""Load the shootout file and work out the score before each kick."""

import numpy as np
import pandas as pd

DIRECTIONS = ("L", "C", "R")
COLUMNS = ("Game_id", "Team", "Zone", "Keeper", "Goal", "Penalty_Number", "Elimination")


def load(path):
    """One row per kick, in order, with the score before the kick.

    `first` is True for the team that kicked first. `lead` is the kicking team's
    lead before the kick. `shot` and `keep` are 0, 1, 2 for left, center, right.
    """
    raw = pd.read_csv(path)
    missing = [c for c in COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    raw = raw.dropna(subset=list(COLUMNS)).copy()
    for column in ("Zone", "Goal", "Penalty_Number", "Elimination"):
        raw[column] = pd.to_numeric(raw[column]).astype(int)
    if not raw["Zone"].between(1, 9).all():
        raise ValueError("Zone must be 1 to 9")
    if not raw[["Goal", "Elimination"]].isin([0, 1]).all().all():
        raise ValueError("Goal and Elimination must be 0 or 1")
    keeper = raw["Keeper"].astype(str).str.strip().str.upper()
    if not keeper.isin(DIRECTIONS).all():
        raise ValueError(f"unknown keeper direction: {sorted(set(keeper) - set(DIRECTIONS))}")

    raw = raw.assign(
        shot=(raw["Zone"] - 1) % 3,  # zones run 1 to 9, left to right, top to bottom
        keep=keeper.map(DIRECTIONS.index),
    ).sort_values(["Game_id", "Penalty_Number"], kind="stable")
    return pd.concat([_with_score(g) for _, g in raw.groupby("Game_id")], ignore_index=True)


def _with_score(game):
    teams = game["Team"].unique()
    if len(teams) != 2:
        raise ValueError(f"shootout {game['Game_id'].iloc[0]} has {len(teams)} teams")
    first = (game["Team"] == game["Team"].iloc[0]).to_numpy()
    goal = game["Goal"].to_numpy()
    margin = np.cumsum(np.where(first, goal, -goal))  # first team's lead after each kick
    before = np.concatenate([[0], margin[:-1]])
    return pd.DataFrame(
        {
            "game": game["Game_id"].to_numpy(),
            "kick": np.arange(1, len(game) + 1),
            "first": first,
            "shot": game["shot"].to_numpy(),
            "keep": game["keep"].to_numpy(),
            "goal": goal,
            "lead": np.where(first, before, -before),
            "elimination": game["Elimination"].to_numpy(),
        }
    )


def cell_counts(kicks):
    """Kicks and goals in each (shot, keeper) cell, as two 3x3 arrays."""
    cell = (kicks["shot"].to_numpy(), kicks["keep"].to_numpy())
    n, goals = np.zeros((3, 3)), np.zeros((3, 3))
    np.add.at(n, cell, 1)
    np.add.at(goals, cell, kicks["goal"].to_numpy())
    return n, goals


def resample_shootouts(kicks, rng):
    """Bootstrap sample that draws whole shootouts, so kicks in one stay together."""
    groups = kicks.groupby("game").indices
    games = list(groups)
    rows = np.concatenate([groups[games[i]] for i in rng.integers(len(games), size=len(games))])
    return kicks.iloc[rows]


def interval(values, level=0.95):
    """Percentile interval, column by column."""
    tail = (1 - level) / 2
    return np.quantile(np.asarray(values, dtype=float), [tail, 1 - tail], axis=0)
