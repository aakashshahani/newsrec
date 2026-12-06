"""Popularity baseline: rank every candidate by how often it was clicked in training.

Do not underestimate this one. On news, recency and popularity are strong signals, and a
popularity model is the honest bar every fancier model has to clear. It also doubles as
the cold-start fallback for the matrix-factorization models, since it needs nothing but
an item id. Unseen items score at the floor (log(1) = 0).
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from newsrec.models.base import Recommender
from newsrec.models.interactions import InteractionData


class PopularityRecommender(Recommender):
    name = "popularity"

    def __init__(self, data: InteractionData):
        # log-damp so a few viral articles don't dominate the scale
        self._pop = {
            nid: float(np.log1p(c))
            for nid, c in zip(data.item_ids, data.item_popularity, strict=True)
        }

    def score(
        self, user_id: str, history: Sequence[str], candidates: Sequence[str]
    ) -> np.ndarray:
        return np.array([self._pop.get(c, 0.0) for c in candidates], dtype=float)
