"""Fit the popularity / SVD / ALS baselines and evaluate them on MIND dev.

Writes each model's metrics to artifacts/results.json and prints a Markdown leaderboard
you can paste into the README. Use --limit to smoke-test on a slice of dev first.
"""
import argparse

import _bootstrap  # noqa: F401

from newsrec.config import get_config
from newsrec.data.loader import read_processed
from newsrec.eval.harness import evaluate
from newsrec.eval.results import to_markdown, update_results
from newsrec.models.interactions import build_interactions
from newsrec.models.mf import build_baselines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="evaluate on first N impressions")
    args = ap.parse_args()

    cfg = get_config()
    results_path = cfg.paths.artifacts / "results.json"

    print("building interaction matrix from train...")
    data = build_interactions(cfg)
    print(f"  users={data.n_users:,}  items={data.n_items:,}  "
          f"nnz={data.matrix.nnz:,}  density={data.matrix.nnz / (data.n_users * data.n_items):.2e}")

    beh_dev = read_processed(cfg, "behaviors", "dev")
    k_values = cfg["eval"]["k_values"]

    print("\nfitting baselines...")
    models = build_baselines(data, cfg)

    board = {}
    for rec in models:
        result = evaluate(rec, beh_dev, k_values=k_values, limit=args.limit)
        print(result.pretty())
        board = update_results(result, results_path)

    print("\nleaderboard:\n")
    print(to_markdown(board))
    print(f"\nsaved -> {results_path}")


if __name__ == "__main__":
    main()
