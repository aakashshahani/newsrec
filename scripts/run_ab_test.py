"""Simulate an A/B test: does the two-tower actually lift click-through over popularity?

Loads the trained models, splits dev users into arms, replays click@1 CTR under each
strategy, and reports the lift with a significance test and a power-based sample size.
Saves artifacts/ab_results.json for the dashboard.
"""
import argparse
import json

import _bootstrap  # noqa: F401

from newsrec.config import get_config
from newsrec.data.loader import read_processed
from newsrec.experiments.ab_test import result_dict, run_ab_test
from newsrec.features.text import load_news_features
from newsrec.models.interactions import build_interactions
from newsrec.models.popularity import PopularityRecommender
from newsrec.models.two_tower import TwoTowerRecommender


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    cfg = get_config()
    beh_dev = read_processed(cfg, "behaviors", "dev")

    print("loading models...")
    data = build_interactions(cfg)
    popularity = PopularityRecommender(data)
    two_tower = TwoTowerRecommender.from_bundle(cfg.paths.artifacts / "two_tower_bundle.npz")

    comparisons = {
        "two_tower_vs_popularity": (popularity, two_tower),
    }

    out = {}
    for name, (a, b) in comparisons.items():
        print(f"\n=== {name} ===")
        result = run_ab_test(a, b, beh_dev, limit=args.limit)
        print(result.pretty())
        out[name] = result_dict(result)

    path = cfg.paths.artifacts / "ab_results.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nsaved -> {path}")


if __name__ == "__main__":
    main()
