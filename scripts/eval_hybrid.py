"""Build the hybrid (popularity + ALS + two-tower + SASRec), tune blend weights, evaluate on dev.

MIND hides its test labels, so tuning has to come out of dev. To keep the reported number
honest, dev users are split by a hash of their id: blend weights are searched on 10% of
users, and the hybrid is scored on the other 90%, alongside the two-tower on exactly the
same impressions so the comparison is fair. (The first version tuned on the first 4,000
dev impressions and then scored all of dev, tuning slice included.)

Writes the hybrid's held-out row to the leaderboard and both models' held-out numbers to
artifacts/hybrid_holdout.json.
"""
import argparse
import hashlib
import json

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
from newsrec.models.two_tower_scorer import TwoTowerScorer


def _load_sasrec(cfg, feat) -> SASRecRecommender:
    p = cfg["models"]["sasrec"]
    model = ContentSASRec(
        feat.embeddings, feat.category_ids, feat.n_categories,
        dim=p["embedding_dim"], max_len=p["max_len"],
        n_blocks=p["n_blocks"], n_heads=p["n_heads"], dropout=p["dropout"],
    )
    model.load_state_dict(torch.load(cfg.paths.artifacts / "sasrec.pt", weights_only=True))
    model.eval()
    return SASRecRecommender(model, feat)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune-share", type=int, default=10, help="percent of dev users to tune on")
    args = ap.parse_args()

    cfg = get_config()
    feat = load_news_features(cfg)
    beh_dev = read_processed(cfg, "behaviors", "dev")
    bucket = beh_dev["user_id"].map(lambda u: int(hashlib.md5(u.encode()).hexdigest(), 16) % 100)
    tune, held_out = beh_dev[bucket < args.tune_share], beh_dev[bucket >= args.tune_share]
    print(f"tuning on {len(tune):,} impressions, reporting on {len(held_out):,} "
          f"(disjoint users)")

    print("loading component models...")
    data = build_interactions(cfg)
    popularity = PopularityRecommender(data)
    als = ALSRecommender(data, **{k: cfg["models"]["als"][k]
                                  for k in ("factors", "regularization", "iterations", "alpha")},
                         seed=cfg.seed)
    two_tower = TwoTowerScorer.from_bundle(cfg.paths.artifacts / "two_tower_bundle.npz")
    sasrec = _load_sasrec(cfg, feat)

    # search a few sensible blends (two-tower carries the most weight, it's strongest)
    grid = [
        {"two_tower": 1.0, "sasrec": 0.5, "als": 0.3, "popularity": 0.2},
        {"two_tower": 1.0, "sasrec": 1.0, "als": 0.3, "popularity": 0.2},
        {"two_tower": 1.0, "sasrec": 0.3, "als": 0.2, "popularity": 0.1},
        {"two_tower": 0.7, "sasrec": 1.0, "als": 0.3, "popularity": 0.2},
    ]
    named = {"popularity": popularity, "als": als, "two_tower": two_tower, "sasrec": sasrec}

    print("\ntuning blend...")
    best_w, best_auc = None, -1.0
    for w in grid:
        hyb = HybridRecommender([(named[k], v) for k, v in w.items()])
        r = evaluate(hyb, tune, k_values=cfg["eval"]["k_values"])
        print(f"  {w}  -> AUC={r.auc:.4f}")
        if r.auc > best_auc:
            best_auc, best_w = r.auc, w

    print(f"\nbest weights: {best_w}")
    hyb = HybridRecommender([(named[k], v) for k, v in best_w.items()])
    result = evaluate(hyb, held_out, k_values=cfg["eval"]["k_values"])
    print(result.pretty())
    tt = evaluate(two_tower, held_out, k_values=cfg["eval"]["k_values"])
    print(tt.pretty())

    (cfg.paths.artifacts / "hybrid_holdout.json").write_text(json.dumps({
        "weights": best_w,
        "tune_impressions": len(tune),
        "held_out_impressions": len(held_out),
        "hybrid": result.as_row(),
        "two_tower": tt.as_row(),
    }, indent=2))
    board = update_results(result, cfg.paths.artifacts / "results.json")
    print("\nleaderboard:\n")
    print(to_markdown(board))


if __name__ == "__main__":
    main()
