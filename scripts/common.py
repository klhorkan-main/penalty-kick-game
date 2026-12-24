"""Paths and small helpers shared by the result scripts."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "WorldCupShootouts.csv"
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "src"))

from penalty.data import interval, load, resample_shootouts  # noqa: E402
from penalty.pressure import NoFiniteFit  # noqa: E402

N_BOOT = 2000


def load_kicks():
    if not CSV.exists():
        sys.exit(f"{CSV} not found. See data/README.md for where to get it.")
    return load(CSV)


def bootstrap(kicks, statistic, seed=0):
    """statistic(sample) for each resample of whole shootouts, stacked into an array.

    A row is NaN if a logistic regression has no finite solution, which happens when some
    group of kicks in the resample all went in. Scripts report how many.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(N_BOOT):
        try:
            rows.append(statistic(resample_shootouts(kicks, rng)))
        except NoFiniteFit:
            rows.append(None)
    blank = np.full_like(np.asarray(next(r for r in rows if r is not None), dtype=float), np.nan)
    return np.array([blank if r is None else r for r in rows], dtype=float)


def estimate(value, draws):
    low, high = interval(draws)
    return {"estimate": value, "low": low, "high": high}


def save(name, result):
    result["data_sha256"] = hashlib.sha256(CSV.read_bytes()).hexdigest()

    def plain(value):
        if isinstance(value, (np.ndarray, np.generic)):
            return value.tolist()
        raise TypeError(type(value))

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(result, indent=1, default=plain) + "\n")
    print(f"wrote results/{name}.json")
