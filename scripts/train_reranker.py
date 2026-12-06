"""Train the LightGBM re-ranker on top of two-tower retrieval and evaluate it on dev.

Features are point-in-time (see features/point_in_time.py). ``--history frozen`` (the
default) gives dev impressions the training window's final counts, like a nightly feature
store; ``--history live`` also counts earlier dev impressions, like a streaming counter.

Saves the booster to artifacts/reranker.txt (LightGBM's text format), updates the results
leaderboard, and prints the AUC difference against the two-tower with a user-clustered 95%
interval, so a small gain isn't mistaken for a real one.

Needs the processed data and the two-tower bundle, not torch.
"""
import argparse
import json
import time

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from newsrec.config import get_config
from newsrec.data.loader import read_processed
from newsrec.eval.grouped import evaluate_rows, impression_users, paired_auc_difference
from newsrec.eval.harness import EvalResult
from newsrec.eval.results import to_markdown, update_results
from newsrec.features.point_in_time import (
    FEATURE_NAMES,
    assemble,
    explode,
    static_features,
    time_features,
)
from newsrec.features.text import load_news_features
from newsrec.models.reranker import make_ranker, save_ranker, training_groups
from newsrec.models.two_tower_scorer import TwoTowerScorer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", choices=["frozen", "live"], default="frozen")
    args = ap.parse_args()

    cfg = get_config()
    feat = load_news_features(cfg)
    scorer = TwoTowerScorer.from_bundle(cfg.paths.artifacts / "two_tower_bundle.npz")
    beh_tr = read_processed(cfg, "behaviors", "train")
    beh_dev = read_processed(cfg, "behaviors", "dev")

    t0 = time.perf_counter()
    ex_tr, ex_dev = explode(beh_tr, "train"), explode(beh_dev, "dev")
    static = np.vstack(
        [static_features(beh_tr, scorer, feat), static_features(beh_dev, scorer, feat)]
    )
    rows = pd.concat([ex_tr, ex_dev], ignore_index=True)
    X = assemble(static, time_features(rows, ex_tr, args.history))
    X_tr, X_dev = X[: len(ex_tr)], X[len(ex_tr):]
    keep, groups, y = training_groups(ex_tr)
    print(f"features: {len(ex_tr):,} train rows ({keep.sum():,} in {len(groups):,} usable "
          f"impressions), {len(ex_dev):,} dev rows, {time.perf_counter() - t0:.0f}s")

    print("\ntraining re-ranker (LightGBM LambdaRank)...")
    t0 = time.perf_counter()
    model = make_ranker(cfg.seed).fit(X_tr[keep], y, group=groups)
    save_ranker(model, cfg.paths.artifacts / "reranker.txt")
    imp = model.feature_importances_ / model.feature_importances_.sum()
    for name, share in sorted(zip(FEATURE_NAMES, imp, strict=True), key=lambda kv: -kv[1]):
        print(f"    {name:14s} {share:6.1%}")

    t1 = time.perf_counter()
    metrics, auc_rr = evaluate_rows(ex_dev, model.predict(X_dev))
    _, auc_tt = evaluate_rows(ex_dev, X_dev[:, FEATURE_NAMES.index("tt_score")])
    seconds = time.perf_counter() - t1
    vs = paired_auc_difference(auc_tt, auc_rr, impression_users(ex_dev))
    print(f"\nre-ranker on dev: {metrics}")
    print(f"AUC minus two-tower: {vs['mean']:+.4f}, 95% CI {vs['ci95']} "
          f"({vs['users']:,} users, {vs['impressions']:,} impressions)")

    result = EvalResult(
        model="reranker", auc=metrics["auc"], mrr=metrics["mrr"],
        ndcg={5: metrics["ndcg@5"], 10: metrics["ndcg@10"]}, coverage=metrics["coverage"],
        n_impressions=len(auc_rr), seconds=seconds,
    )
    board = update_results(result, cfg.paths.artifacts / "results.json")
    (cfg.paths.artifacts / "reranker_vs_two_tower.json").write_text(
        json.dumps({"history": args.history, **vs}, indent=2)
    )
    print(f"\ntrained in {t1 - t0:.0f}s\n\nleaderboard:\n")
    print(to_markdown(board))


if __name__ == "__main__":
    main()
