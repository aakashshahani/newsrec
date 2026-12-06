"""Where did the re-ranker's regression come from? Retrain it under each feature definition.

Same LightGBM LambdaRank model, same training impressions, same dev evaluation; only the
popularity / age / cold-item features change:

    leaky       the original: training-window totals on every row (the label leaks in)
    frozen      point-in-time; dev sees the training window's final counts
    live        point-in-time; dev also sees earlier dev impressions' clicks
    score_only  control: the two-tower score alone

Each variant is compared with the two-tower on the same impressions, with a 95% interval
on the AUC difference from a user-level cluster bootstrap. Writes
artifacts/reranker_ablation.json. Needs the processed data and the two-tower bundle, not
torch.

    python scripts/reranker_ablation.py
"""
import json
import time

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from newsrec.config import get_config
from newsrec.data.loader import read_processed
from newsrec.eval.grouped import evaluate_rows, impression_users, paired_auc_difference
from newsrec.features.point_in_time import (
    FEATURE_NAMES,
    assemble,
    explode,
    static_features,
    time_features,
)
from newsrec.features.text import load_news_features
from newsrec.models.reranker import make_ranker, training_groups
from newsrec.models.two_tower_scorer import TwoTowerScorer


def main() -> None:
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
    keep, groups, y = training_groups(ex_tr)
    users = impression_users(ex_dev)
    print(f"features for {len(ex_tr):,} train and {len(ex_dev):,} dev rows "
          f"in {time.perf_counter() - t0:.0f}s")

    tt_metrics, auc_tt = evaluate_rows(ex_dev, static[len(ex_tr):, 0])
    results = {"two_tower_alone": tt_metrics}
    print(f"{'two_tower_alone':12s} {tt_metrics}")

    for variant in ("leaky", "frozen", "live", "score_only"):
        t0 = time.perf_counter()
        timed = time_features(rows, ex_tr, "frozen" if variant == "score_only" else variant)
        X = assemble(static, timed)
        cols = [0] if variant == "score_only" else list(range(len(FEATURE_NAMES)))
        X_tr, X_dev = X[: len(ex_tr)][keep][:, cols], X[len(ex_tr):][:, cols]

        model = make_ranker(cfg.seed).fit(X_tr, y, group=groups)
        res, auc = evaluate_rows(ex_dev, model.predict(X_dev))
        res["auc_minus_two_tower"] = paired_auc_difference(auc_tt, auc, users)
        imp = model.feature_importances_ / max(model.feature_importances_.sum(), 1)
        res["feature_importance"] = {
            FEATURE_NAMES[c]: round(float(v), 4) for c, v in zip(cols, imp, strict=True)
        }
        res["seconds"] = round(time.perf_counter() - t0, 1)
        results[variant] = res
        d = res["auc_minus_two_tower"]
        print(f"{variant:12s} auc={res['auc']} mrr={res['mrr']} ndcg@10={res['ndcg@10']} "
              f"cov={res['coverage']}  vs two-tower {d['mean']:+.4f} {d['ci95']}")

    out = cfg.paths.artifacts / "reranker_ablation.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
