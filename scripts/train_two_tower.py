"""Train the two-tower retriever, evaluate it on MIND dev, and build the FAISS index.

Saves three artifacts:
    two_tower.pt            full model state (reproducibility)
    two_tower_bundle.npz    numpy serving bundle (item vectors + attention params)
    ann.faiss / ann_ids.npy the HNSW index the API retrieves from
"""
import argparse

import _bootstrap  # noqa: F401
import torch

from newsrec.config import get_config
from newsrec.data.loader import read_processed
from newsrec.eval.harness import evaluate
from newsrec.eval.results import to_markdown, update_results
from newsrec.features.text import load_news_features
from newsrec.models.two_tower import TwoTowerRecommender, train_two_tower
from newsrec.serving.ann import build_index, save_index


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="evaluate on first N impressions")
    ap.add_argument("--epochs", type=int, default=None, help="override config epochs")
    ap.add_argument("--device", default="cpu", help="cuda trains faster on a GPU")
    args = ap.parse_args()

    cfg = get_config()
    if args.epochs is not None:
        cfg["models"]["two_tower"]["epochs"] = args.epochs

    print("loading content features...")
    feat = load_news_features(cfg)
    print(f"  {len(feat.news_ids):,} articles, dim={feat.dim}, {feat.n_categories} categories")

    beh_tr = read_processed(cfg, "behaviors", "train")
    beh_dev = read_processed(cfg, "behaviors", "dev")

    print("\ntraining two-tower...")
    model = train_two_tower(feat, beh_tr, cfg, device=args.device)

    torch.save(model.state_dict(), cfg.paths.artifacts / "two_tower.pt")
    rec = TwoTowerRecommender(model, feat)
    rec.save_bundle(cfg.paths.artifacts / "two_tower_bundle.npz")

    print("\nbuilding FAISS index over item vectors...")
    a = cfg["serving"]["ann"]
    ann = build_index(rec.item_vecs, rec.news_ids, hnsw_m=a["hnsw_m"],
                      ef_construction=a["ef_construction"], ef_search=a["ef_search"])
    save_index(ann, cfg)
    print(f"  indexed {ann.index.ntotal:,} articles (dim={ann.dim})")

    print("\nevaluating on dev...")
    result = evaluate(rec, beh_dev, k_values=cfg["eval"]["k_values"], limit=args.limit)
    print(result.pretty())

    board = update_results(result, cfg.paths.artifacts / "results.json")
    print("\nleaderboard:\n")
    print(to_markdown(board))


if __name__ == "__main__":
    main()
