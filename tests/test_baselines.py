"""The baselines' cold-start fallback: a cold user or item degrades to popularity."""
import numpy as np
from scipy.sparse import csr_matrix

from newsrec.models.interactions import InteractionData
from newsrec.models.mf import _FactorRecommender, _zscore
from newsrec.models.popularity import PopularityRecommender


def _data():
    users = np.array(["U1", "U2"])
    items = np.array(["N1", "N2", "N3"])
    m = csr_matrix(np.array([[1, 1, 0], [0, 1, 1]], dtype=np.float32))
    return InteractionData(
        user_ids=users,
        item_ids=items,
        u_index={u: i for i, u in enumerate(users)},
        i_index={n: i for i, n in enumerate(items)},
        matrix=m,
        item_popularity=np.array([5, 50, 1]),
    )


class _Fixed(_FactorRecommender):
    """Factor model with hand-set factors, so the expected scores are known."""

    name = "fixed"

    def __init__(self, data):
        super().__init__(data)
        self.user_factors = np.array([[1.0, 0.0], [0.0, 1.0]])
        # U1 prefers N3 > N1 > N2, the reverse of popularity (N2 > N1 > N3)
        self.item_factors = np.array([[2.0, 0.0], [1.0, 0.0], [3.0, 0.0]])


def _pop_z(cands, pop):
    return _zscore(np.array([np.log1p(pop.get(c, 0)) for c in cands], dtype=float))


POP = {"N1": 5, "N2": 50, "N3": 1}


def test_popularity_scores_log_counts_and_zero_for_unseen():
    rec = PopularityRecommender(_data())
    s = rec.score("U1", [], ["N2", "N1", "NEW"])
    assert np.allclose(s, [np.log1p(50), np.log1p(5), 0.0])


def test_cold_user_falls_back_to_popularity():
    rec = _Fixed(_data())
    cands = ["N1", "N2", "N3", "NEW"]
    s = rec.score("UNKNOWN", [], cands)
    assert np.allclose(s, _pop_z(cands, POP))
    assert np.argmax(s) == 1  # N2 is the most popular


def test_warm_user_with_only_cold_items_falls_back_to_popularity():
    rec = _Fixed(_data())
    cands = ["NEW1", "NEW2"]
    s = rec.score("U1", [], cands)
    # unseen items have no popularity either, so this is a flat, finite slate, never NaN
    assert np.allclose(s, _pop_z(cands, POP))
    assert np.isfinite(s).all()


def test_mixed_slate_uses_model_where_warm_and_popularity_where_cold():
    rec = _Fixed(_data())
    cands = ["N1", "N2", "N3", "NEW"]
    s = rec.score("U1", [], cands)
    model = np.array([2.0, 1.0, 3.0])
    expected_warm = (model - model.mean()) / model.std()
    assert np.allclose(s[:3], expected_warm)  # model order, not popularity order
    assert np.argmax(s[:3]) == 2
    assert np.isclose(s[3], _pop_z(cands, POP)[3])
    assert np.isfinite(s).all()


def test_zscore_masks_and_handles_constants():
    x = np.array([1.0, 3.0, np.nan])
    z = _zscore(x, ~np.isnan(x))
    assert np.allclose(z[:2], [-1.0, 1.0])
    assert np.allclose(_zscore(np.array([4.0, 4.0])), [0.0, 0.0])
    assert np.allclose(_zscore(np.array([])), [])
