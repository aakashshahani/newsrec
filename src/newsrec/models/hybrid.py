"""Hybrid recommender: blend several models' scores into one ranking.

Collaborative filtering, content, and sequential models make different mistakes, so a
weighted blend usually beats any single one. The catch is scale: a dot product from the
two-tower and a log-popularity score do not live on the same axis, and summing them raw
lets whichever has the larger spread dominate. We z-score each component within the
impression first, then take a weighted sum, so the weights mean what they say.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from newsrec.models.base import Recommender


def _zscore(x: np.ndarray) -> np.ndarray:
    sd = float(np.std(x))
    if sd < 1e-8:
        return np.zeros_like(x)
    return (x - float(np.mean(x))) / sd


class HybridRecommender(Recommender):
    def __init__(self, components: list[tuple[Recommender, float]], name: str = "hybrid"):
        if not components:
            raise ValueError("hybrid needs at least one component")
        self.components = components
        self.name = name

    def score(
        self, user_id: str, history: Sequence[str], candidates: Sequence[str]
    ) -> np.ndarray:
        total = np.zeros(len(candidates), dtype=float)
        for rec, w in self.components:
            total += w * _zscore(np.asarray(rec.score(user_id, history, candidates), dtype=float))
        return total
