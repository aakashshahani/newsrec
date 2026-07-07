"""Unit tests for the re-ranker feature construction (no trained artifacts needed)."""
import numpy as np

from newsrec.features import ranking
from newsrec.features.ranking import FEATURE_NAMES, RankingFeaturizer
from newsrec.models.base import Recommender


class _FakeTT(Recommender):
    name = "tt"

    def score(self, user_id, history, candidates):
        # deterministic: score = index, so ranking is well-defined
        return np.arange(len(candidates), dtype=float)


def _make_featurizer(monkeypatch):
    """Build a RankingFeaturizer without touching disk by stubbing table construction."""
    fz = RankingFeaturizer.__new__(RankingFeaturizer)
    fz.tt = _FakeTT()
    fz.news_cat = {"A": 1, "B": 2, "C": 1, "H1": 1, "H2": 2}
    fz.warm = {"A", "B"}                 # C is cold
    fz.pop_log = {"A": 2.0, "B": 1.0}    # C has no popularity
    fz.age = {"A": 10.0, "B": 5.0}       # C has no age
    return fz


def test_feature_matrix_shape_and_names(monkeypatch):
    fz = _make_featurizer(monkeypatch)
    X = fz.compute("U1", ["H1", "H2"], ["A", "B", "C"])
    assert X.shape == (3, len(FEATURE_NAMES))


def test_cold_item_flag_and_defaults(monkeypatch):
    fz = _make_featurizer(monkeypatch)
    X = fz.compute("U1", ["H1", "H2"], ["A", "B", "C"])
    cold_col = FEATURE_NAMES.index("is_cold_item")
    pop_col = FEATURE_NAMES.index("pop_log")
    age_col = FEATURE_NAMES.index("age_hours")
    # C is cold: flagged, zero popularity, and treated as freshest (age 0)
    assert X[2, cold_col] == 1.0 and X[0, cold_col] == 0.0
    assert X[2, pop_col] == 0.0
    assert X[2, age_col] == ranking._COLD_AGE


def test_category_match_features(monkeypatch):
    fz = _make_featurizer(monkeypatch)
    # history is one category-1 (H1) and one category-2 (H2)
    X = fz.compute("U1", ["H1", "H2"], ["A", "B", "C"])
    match_col = FEATURE_NAMES.index("cat_match")
    frac_col = FEATURE_NAMES.index("cat_frac")
    # A and C are category 1, B is category 2, all appear in history
    assert X[0, match_col] == 1.0
    assert np.isclose(X[0, frac_col], 0.5)      # half the history is category 1
