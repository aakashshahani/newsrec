"""Hand-checked cases for the MIND ranking metrics."""
import math

import numpy as np

from newsrec.eval.metrics import auc_score, mrr_score, ndcg_score


def test_perfect_ranking():
    y = np.array([0, 1])
    s = np.array([0.1, 0.9])
    assert mrr_score(y, s) == 1.0
    assert ndcg_score(y, s, 10) == 1.0
    assert auc_score(y, s) == 1.0


def test_worst_ranking_auc_zero():
    # both positives get the lowest scores
    y = np.array([1, 0, 1, 0])
    s = np.array([0.2, 0.9, 0.1, 0.5])
    assert auc_score(y, s) == 0.0
    assert math.isclose(mrr_score(y, s), (1 / 3 + 1 / 4) / 2, rel_tol=1e-9)
    assert math.isclose(ndcg_score(y, s, 10), 0.9307 / 1.6309, rel_tol=1e-3)


def test_auc_degenerate_is_nan():
    assert math.isnan(auc_score(np.array([1, 1, 1]), np.array([0.1, 0.2, 0.3])))
    assert math.isnan(auc_score(np.array([0, 0]), np.array([0.5, 0.9])))


def test_ndcg_all_zero_labels_is_zero():
    assert ndcg_score(np.array([0, 0, 0]), np.array([0.1, 0.9, 0.3]), 10) == 0.0
