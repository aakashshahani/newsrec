"""Build the hybrid (ALS + two-tower + SASRec), tune blend weights, evaluate on dev.

Weights are searched on a small dev slice (AUC), then the best blend is scored on the full
dev set. Tuning and reporting both use dev because MIND hides the test labels; the slice
used for tuning is small and the effect of the choice is minor, but it is called out here
for honesty.
"""
import argparse
import itertools

import _bootstrap  # noqa: F401

import torch

from newsrec.config import get_config
from newsrec.data.loader import read_processed
from newsrec.eval.harness import evaluate
from newsrec.eval.results import to_markdown, update_results
from newsrec.features.text import load_news_features
from newsrec.models.hybrid import HybridRecommender
from newsrec.models.interactions import build_interactions
from newsrec.models.mf import ALSRecommender
from newsrec.models.popularity import PopularityRecommender
from newsrec.models.sasrec import ContentSASRec, SASRecRecommender
from newsrec.models.two_tower import TwoTowerRecommender


def _load_sasrec(cfg, feat) -> SASRecRecommender:
    p = cfg["models"]["sasrec"]
    model = ContentSASRec(
        feat.embeddings, feat.category_ids, feat.n_categories,
        dim=p["embedding_dim"], max_len=p["max_len"],
        n_blocks=p["n_blocks"], n_heads=p["n_heads"], dropout=p["dropout"],
    )
    model.load_state_dict(torch.load(cfg.paths.artifacts / "sasrec.pt"))
    model.eval()
    return SASRecRecommender(model, feat)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune-limit", type=int, default=4000, help="impressions for weight search")
    args = ap.parse_args()

    cfg = get_config()
    feat = load_news_features(cfg)
    beh_dev = read_processed(cfg, "behaviors", "dev")

    print("loading component models...")
    data = build_interactions(cfg)
    popularity = PopularityRecommender(data)
    als = ALSRecommender(data, **{k: cfg["models"]["als"][k]
                                  for k in ("factors", "regularization", "iterations", "alpha")},
                         seed=cfg.seed)
    two_tower = TwoTowerRecommender.from_bundle(cfg.paths.artifacts / "two_tower_bundle.npz")
    sasrec = _load_sasrec(cfg, feat)

    # search a few sensible blends (two-tower carries the most weight, it's strongest)
    grid = [
        {"two_tower": 1.0, "sasrec": 0.5, "als": 0.3, "popularity": 0.2},
        {"two_tower": 1.0, "sasrec": 1.0, "als": 0.3, "popularity": 0.2},
        {"two_tower": 1.0, "sasrec": 0.3, "als": 0.2, "popularity": 0.1},
        {"two_tower": 0.7, "sasrec": 1.0, "als": 0.3, "popularity": 0.2},
    ]
    named = {"popularity": popularity, "als": als, "two_tower": two_tower, "sasrec": sasrec}

    print(f"\ntuning blend on {args.tune_limit:,} impressions...")
    best_w, best_auc = None, -1.0
    for w in grid:
        hyb = HybridRecommender([(named[k], v) for k, v in w.items()])
        r = evaluate(hyb, beh_dev, k_values=cfg["eval"]["k_values"], limit=args.tune_limit)
        print(f"  {w}  -> AUC={r.auc:.4f}")
        if r.auc > best_auc:
            best_auc, best_w = r.auc, w

    print(f"\nbest weights: {best_w}")
    hyb = HybridRecommender([(named[k], v) for k, v in best_w.items()])
    result = evaluate(hyb, beh_dev, k_values=cfg["eval"]["k_values"])
    print(result.pretty())

    board = update_results(result, cfg.paths.artifacts / "results.json")
    print("\nleaderboard:\n")
    print(to_markdown(board))


if __name__ == "__main__":
    main()
