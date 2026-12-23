"""Make `import newsrec` work whether or not the package was pip-installed.

Each script imports this first. It adds the repo's src/ to sys.path so you can run
`python scripts/foo.py` straight from a fresh clone without `pip install -e .`.
"""
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

# On Windows, reading Parquet crashes Python if torch was loaded before pyarrow.
import pyarrow.parquet  # noqa: E402, F401
