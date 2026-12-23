"""Torch-free two-tower scoring, for serving.

The trained two-tower is exported as a numpy bundle: precomputed item vectors plus the
user-attention parameters. This class loads that bundle and pools a history into a user
vector with numpy alone, so the API and dashboard image never needs torch installed.
``TwoTowerRecommender`` (in two_tower.py) extends it with construction from a live model.
"""
from __future__ import annotations

import numpy as np

from newsrec.models.base import Recommender


def top_k(scores: np.ndarray, k: int, skip=()) -> list[int]:
    """Indices of the k highest scores, leaving out ``skip``. Equal scores go to the lower
    index, so the order is deterministic (the site's JavaScript breaks ties the same way)."""
    skip = set(skip)
    order = np.argsort(-np.asarray(scores), kind="stable")
    return [int(i) for i in order if int(i) not in skip][:k]


class TwoTowerScorer(Recommender):
    name = "two_tower"

    item_vecs: np.ndarray
    news_ids: np.ndarray
    id_index: dict[str, int]

    @classmethod
    def from_bundle(cls, path) -> TwoTowerScorer:
        obj = cls.__new__(cls)
        # allow_pickle=False: a bundle is plain arrays, and unpickling a tampered file
        # could run code
        z = np.load(path, allow_pickle=False)
        obj.item_vecs = z["item_vecs"].astype(np.float32)
        obj.news_ids = z["news_ids"]
        obj.id_index = {nid: i for i, nid in enumerate(obj.news_ids)}
        obj._Wp, obj._bp, obj._q = z["Wp"], z["bp"], z["q"]
        return obj

    def _user_vector(self, history) -> np.ndarray:
        # Pools the whole history even though training saw at most the last
        # max_history (50) clicks. Measured on all dev impressions (19.6% have more
        # than 50) with the first, 5-epoch model: last-50 scores AUC 0.6518, the full
        # history 0.6523, so the
        # attention pool generalizes to longer lists and truncating would only lose.
        rows = [self.id_index[n] for n in history if n in self.id_index]
        if not rows:
            return np.zeros(self.item_vecs.shape[1], dtype=np.float32)
        h = self.item_vecs[rows]                                   # (L, d)
        a = np.tanh(h @ self._Wp.T + self._bp) @ self._q           # (L,)
        w = np.exp(a - a.max())
        w /= w.sum()
        return (w[:, None] * h).sum(axis=0)                        # (d,)

    def score(self, user_id, history, candidates) -> np.ndarray:
        u = self._user_vector(history)
        rows = [self.id_index.get(c, -1) for c in candidates]
        out = np.zeros(len(candidates), dtype=np.float32)
        known = [i for i, r in enumerate(rows) if r >= 0]
        if known:
            mat = self.item_vecs[[rows[i] for i in known]]         # (k, d)
            out[known] = mat @ u
        return out
