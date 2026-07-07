"""Collect EvalResults into a JSON leaderboard and a Markdown table.

Every model writes its row here so the README table and the dashboard read from one
source of truth. Re-running a model overwrites its row rather than appending a duplicate.
"""
from __future__ import annotations

import json
from pathlib import Path

from newsrec.eval.harness import EvalResult

_COLUMNS = ["model", "auc", "mrr", "ndcg@5", "ndcg@10", "coverage", "impr/s"]


def update_results(result: EvalResult, path: Path) -> dict[str, dict]:
    path.parent.mkdir(parents=True, exist_ok=True)
    board: dict[str, dict] = {}
    if path.exists():
        board = json.loads(path.read_text(encoding="utf-8"))
    board[result.model] = result.as_row()
    path.write_text(json.dumps(board, indent=2), encoding="utf-8")
    return board


def to_markdown(board: dict[str, dict]) -> str:
    header = "| " + " | ".join(_COLUMNS) + " |"
    sep = "| " + " | ".join("---" for _ in _COLUMNS) + " |"
    lines = [header, sep]
    for row in board.values():
        cells = [str(row.get(c, "")) for c in _COLUMNS]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
