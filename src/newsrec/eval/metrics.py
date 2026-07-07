"""MIND's official impression-ranking metrics.

MIND is scored per impression. Each impression is a candidate list with binary click
labels, and a model outputs a score per candidate. We compute AUC, MRR, and nDCG@k on
each impression, then average across impressions. These implementations match the ones
used in the MIND leaderboard so numbers here are comparable to published results.

All functions take 1-D arrays for a single impression:
    y_true  : 0/1 click labels
    y_score : model scores (higher = more likely to be clicked)
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def dcg_score(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    order = np.argsort(y_score)[::-1][:k]
    gains = (2 ** np.take(y_true, order)) - 1
    discounts = np.log2(np.arange(len(order)) + 2)
    return float(np.sum(gains / discounts))


def ndcg_score(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    ideal = dcg_score(y_true, y_true, k)
    if ideal == 0:
        return 0.0
    return dcg_score(y_true, y_score, k) / ideal


def mrr_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(y_score)[::-1]
    ranked = np.take(y_true, order)
    rr = ranked / (np.arange(len(ranked)) + 1)
    denom = np.sum(y_true)
    if denom == 0:
        return 0.0
    return float(np.sum(rr) / denom)


def auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """ROC AUC via the Mann-Whitney U rank statistic (fast, tie-aware).

    Returns NaN for degenerate impressions (all clicks or no clicks), which the
    harness drops from the AUC average, matching standard MIND scoring.
    """
    n_pos = float(np.sum(y_true))
    n_neg = float(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(y_score)
    return float((np.sum(ranks[y_true == 1]) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
