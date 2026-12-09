"""Guard the write-up against claims the saved numbers don't support.

Each phrase below was once in the README or the site and was wrong or overstated:
coverage did not "nearly double" (0.397 -> 0.571), coverage is not a diversity measure
(a random ranker scores higher), the A/B replay is click@1 on logged slates against a
near-random control, not a CTR win, and the held-out set is MIND's dev set, not its test set.
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = [
    ROOT / "README.md",
    ROOT / "docs" / "DESIGN.md",
    ROOT / "site" / "index.html",
    ROOT / "site" / "app.js",
]

BANNED = [
    "nearly doubl",
    "diversity check",
    "diversity signal",
    "unambiguous ctr",
    "test impressions",
    "test day",
    "genuinely strong prior",
    "274 impressions per arm",
]


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_no_overstated_claims(path):
    text = path.read_text(encoding="utf-8").lower()
    found = [phrase for phrase in BANNED if phrase in text]
    assert not found, f"{path.name} still says {found}"


def test_readme_states_coverage_numbers():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "from 40% to 57%" in text
