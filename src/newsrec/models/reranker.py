"""LightGBM re-ranker: the second stage of a retrieve-then-rank system.

Retrieval (the two-tower plus FAISS) narrows the catalog to a slate of candidates. This
stage re-orders the slate with a gradient-boosted ranking model trained with LambdaRank,
which optimizes the ordering directly rather than a pointwise score. It sees the two-tower
score plus what the content tower can't express: how popular and how fresh an article is,
and how well its category fits the reader. Every one of those features is computed as of
the impression's own time (features/point_in_time.py); the first version computed them
over the whole training log, which leaked the label and cost 0.047 AUC.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def make_ranker(seed: int = 42):
    from lightgbm import LGBMRanker

    return LGBMRanker(
        objective="lambdarank",
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )


def training_groups(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Which rows to train on, the LambdaRank group sizes, and the labels.

    A group is one impression. Only impressions with at least one click and one non-click
    say anything about ordering, so the rest are dropped.
    """
    per_imp = rows.groupby("impression_id", sort=False)["label"].agg(["sum", "size"])
    usable = per_imp.index[(per_imp["sum"] > 0) & (per_imp["sum"] < per_imp["size"])]
    keep = rows["impression_id"].isin(usable).to_numpy()
    groups = rows.loc[keep].groupby("impression_id", sort=False).size().to_numpy()
    return keep, groups, rows.loc[keep, "label"].to_numpy()


def save_ranker(model, path: Path) -> None:
    """LightGBM's own text format: readable, and loadable without pickle."""
    model.booster_.save_model(str(path))
