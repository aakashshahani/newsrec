"""Unit tests for the model-combining and experiment logic (no trained artifacts needed)."""
import numpy as np

from newsrec.experiments.ab_test import _arm, _click_at_1
from newsrec.models.base import Recommender
from newsrec.models.hybrid import HybridRecommender, _zscore


class _Fixed(Recommender):
    """Returns a preset score per candidate id, for deterministic tests."""

    def __init__(self, mapping, name="fixed"):
        self.mapping = mapping
        self.name = name

    def score(self, user_id, history, candidates):
        return np.array([self.mapping.get(c, 0.0) for c in candidates], dtype=float)


def test_zscore_constant_is_zero():
    assert np.allclose(_zscore(np.array([3.0, 3.0, 3.0])), 0.0)


def test_hybrid_weights_shift_ranking():
    a = _Fixed({"x": 10.0, "y": 0.0})   # prefers x
    b = _Fixed({"x": 0.0, "y": 10.0})   # prefers y
    cands = ["x", "y"]

    heavy_a = HybridRecommender([(a, 1.0), (b, 0.01)])
    heavy_b = HybridRecommender([(a, 0.01), (b, 1.0)])
    assert heavy_a.score("u", [], cands)[0] > heavy_a.score("u", [], cands)[1]
    assert heavy_b.score("u", [], cands)[1] > heavy_b.score("u", [], cands)[0]


def test_arm_is_deterministic_and_splits():
    assert _arm("U1") == _arm("U1")
    arms = [_arm(f"U{i}") for i in range(1000)]
    frac_a = arms.count("A") / len(arms)
    assert 0.4 < frac_a < 0.6           # roughly balanced


class _Row:
    def __init__(self, user_id, history, impression_news, impression_labels):
        self.user_id = user_id
        self.history = history
        self.impression_news = impression_news
        self.impression_labels = impression_labels


def test_click_at_1_counts_top_ranked_hit():
    rec = _Fixed({"a": 5.0, "b": 1.0})
    rows = [
        _Row("U1", [], ["a", "b"], [1, 0]),   # top pick 'a' clicked -> hit
        _Row("U2", [], ["a", "b"], [0, 1]),   # top pick 'a' not clicked -> miss
    ]
    clicks, n = _click_at_1(rec, rows)
    assert (clicks, n) == (1, 2)
