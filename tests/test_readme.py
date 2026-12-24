"""The estimates listed in results/summary.json have to appear in the README as written."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = json.loads((ROOT / "results" / "summary.json").read_text())


@pytest.mark.parametrize("name", SUMMARY)
def test_number_appears_in_readme(name):
    assert SUMMARY[name] in (ROOT / "README.md").read_text()
