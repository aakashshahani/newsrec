"""Score a model given as one long array of per-candidate scores, and compare two models.

The harness in harness.py asks a Recommender to score one impression at a time. The
re-ranker can't work that way: its features depend on when each impression happened, so
they're built for the whole log at once. This module scores that flat layout with the same
metric definitions, and adds the comparison that matters when two models are close: a
confidence interval on the AUC difference, resampled by user, since one user's impressions
are correlated and treating them as independent makes the interval too narrow.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from newsrec.eval.metrics import auc_score, mrr_score, ndcg_score


def evaluate_rows(
    rows: pd.DataFrame,
    scores: np.ndarray,
    k_values: tuple[int, ...] = (5, 10),
    coverage_k: int = 10,
) -> tuple[dict[str, float], np.ndarray]:
    """MIND metrics for an exploded frame (one row per candidate, impressions contiguous).

    Returns the averaged metrics, identical in definition to ``harness.evaluate``, and the
    per-impression AUC (NaN where an impression has no click or no non-click).
    """
    labels = rows["label"].to_numpy()
    news = rows["news_id"].to_numpy()
    bounds = np.flatnonzero(np.diff(rows["impression_id"].to_numpy())) + 1
    splits = (np.split(labels, bounds), np.split(scores, bounds), np.split(news, bounds))
    aucs, mrrs, ndcgs = [], [], {k: [] for k in k_values}
    recommended: set[str] = set()
    for y, s, ids in zip(*splits, strict=True):
        aucs.append(auc_score(y, s))
        mrrs.append(mrr_score(y, s))
        for k in k_values:
            ndcgs[k].append(ndcg_score(y, s, k))
        recommended.update(ids[np.argsort(s)[::-1][:coverage_k]].tolist())
    auc = np.asarray(aucs)
    out = {"auc": np.nanmean(auc), "mrr": np.mean(mrrs)}
    out.update({f"ndcg@{k}": np.mean(v) for k, v in ndcgs.items()})
    out["coverage"] = len(recommended) / len(set(news.tolist()))
    return {k: round(float(v), 4) for k, v in out.items()}, auc


def impression_users(rows: pd.DataFrame) -> np.ndarray:
    """The user behind each impression, in the order ``evaluate_rows`` returns them."""
    first = np.r_[0, np.flatnonzero(np.diff(rows["impression_id"].to_numpy())) + 1]
    return rows["user_id"].to_numpy()[first]


def paired_auc_difference(
    auc_a: np.ndarray, auc_b: np.ndarray, users: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> dict[str, float]:
    """Mean per-impression AUC of b minus a, with a 95% interval from a user-level
    cluster bootstrap (resample users with replacement, keep each user's impressions)."""
    ok = ~(np.isnan(auc_a) | np.isnan(auc_b))
    diff = (auc_b - auc_a)[ok]
    codes, _ = pd.factorize(users[ok])
    n_users = codes.max() + 1
    sums = np.bincount(codes, weights=diff, minlength=n_users)
    counts = np.bincount(codes, minlength=n_users).astype(float)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n_users, n_users), minlength=n_users)
        boots[b] = (w @ sums) / (w @ counts)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "mean": round(float(diff.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "impressions": int(ok.sum()),
        "users": int(n_users),
    }
