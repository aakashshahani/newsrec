"""Train the LightGBM re-ranker on top of two-tower retrieval and evaluate on dev.

Saves the booster to artifacts/reranker.txt and updates the results leaderboard. Prints
feature importance so you can see how much the freshness/popularity/context features add
on top of the retrieval score.
"""
import argparse

import _bootstrap  # noqa: F401

import joblib

from newsrec.config import get_config
from newsrec.data.loader import read_processed
from newsrec.eval.harness import evaluate
from newsrec.eval.results import to_markdown, update_results
from newsrec.features.ranking import RankingFeaturizer
from newsrec.features.text import load_news_features
from newsrec.models.reranker import LGBMReranker
from newsrec.models.two_tower import TwoTowerRecommender


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-limit", type=int, default=None, help="train on first N impressions")
    ap.add_argument("--eval-limit", type=int, default=None, help="eval on first N impressions")
    args = ap.parse_args()

    cfg = get_config()
    feat = load_news_features(cfg)
    beh_tr = read_processed(cfg, "behaviors", "train")
    beh_dev = read_processed(cfg, "behaviors", "dev")
    if args.train_limit:
        beh_tr = beh_tr.head(args.train_limit)

    print("loading two-tower (retrieval stage)...")
    tt = TwoTowerRecommender.from_bundle(cfg.paths.artifacts / "two_tower_bundle.npz")
    featurizer = RankingFeaturizer(tt, feat, cfg)

    print("\ntraining re-ranker (LightGBM LambdaRank)...")
    reranker = LGBMReranker(featurizer).fit(beh_tr, cfg)

    print("\n  feature importance:")
    for name, share in sorted(reranker.feature_importance().items(), key=lambda kv: -kv[1]):
        print(f"    {name:14s} {share:6.1%}")

    joblib.dump(reranker.booster, cfg.paths.artifacts / "reranker.txt")

    print("\nevaluating on dev...")
    result = evaluate(reranker, beh_dev, k_values=cfg["eval"]["k_values"], limit=args.eval_limit)
    print(result.pretty())

    board = update_results(result, cfg.paths.artifacts / "results.json")
    print("\nleaderboard:\n")
    print(to_markdown(board))


if __name__ == "__main__":
    main()
