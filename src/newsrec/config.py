"""Config loading and path resolution.

Everything reads its settings from config.yaml through get_config(). Paths in the
config are relative to the repo root, and resolved to absolute paths here so scripts
work no matter what directory you run them from.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

# repo root = two levels up from this file (src/newsrec/config.py -> repo root)
REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "config.yaml"


@dataclass(frozen=True)
class Paths:
    """Resolved absolute directories the pipeline reads from and writes to."""

    root: Path
    raw: Path
    processed: Path
    artifacts: Path

    def ensure(self) -> "Paths":
        for p in (self.raw, self.processed, self.artifacts):
            p.mkdir(parents=True, exist_ok=True)
        return self


class Config:
    """Thin wrapper over the parsed YAML with dotted access and resolved paths."""

    def __init__(self, raw: dict[str, Any]):
        self._raw = raw
        data = raw["data"]
        self.paths = Paths(
            root=REPO_ROOT,
            raw=REPO_ROOT / data["raw_dir"],
            processed=REPO_ROOT / data["processed_dir"],
            artifacts=REPO_ROOT / raw["artifacts_dir"],
        )

    def __getitem__(self, key: str) -> Any:
        return self._raw[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self._raw.get(key, default)

    @property
    def seed(self) -> int:
        return int(self._raw.get("seed", 42))

    @property
    def variant(self) -> str:
        return self._raw["data"]["variant"]

    def download_urls(self) -> dict[str, str]:
        """URLs for the configured MIND variant (train/dev[/test])."""
        return self._raw["data"]["urls"][self.variant]

    @property
    def raw(self) -> dict[str, Any]:
        return self._raw


@lru_cache(maxsize=1)
def get_config(path: str | Path | None = None) -> Config:
    cfg_path = Path(path) if path else CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return Config(raw)
