"""Matrix-factorization baselines: SVD and implicit ALS.

Both learn a latent vector per user and per item from the interaction matrix, then score
a (user, item) pair by their dot product. The catch on MIND is cold-start: a huge share of
dev users and items never appear in training, so the model has no vector for them.

We handle that honestly. Warm (user, item) pairs get the model's dot product; anything the
model cannot represent falls back to popularity. To combine the two without one signal's
scale swamping the other, we z-score each source within the impression before coalescing.
That keeps the ranking sensible whether an impression is fully warm, fully cold, or mixed,
and it makes the cold-start weakness of pure ID-based CF measurable instead of hidden.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.decomposition import TruncatedSVD

from newsrec.config import Config, get_config
from newsrec.models.base import Recommender
from newsrec.models.interactions import InteractionData


def _zscore(x: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Standardize x (optionally over a boolean mask of valid entries)."""
    vals = x if mask is None else x[mask]
    if vals.size == 0:
        return np.zeros_like(x)
    mu = float(np.mean(vals))
    sd = float(np.std(vals))
    sd = sd if sd > 1e-8 else 1.0
    return (x - mu) / sd


class _FactorRecommender(Recommender):
    """Shared scoring logic for any model exposing user/item factors + id maps."""

    def __init__(self, data: InteractionData):
        self._u_index = data.u_index
        self._i_index = data.i_index
        self._log_pop = np.log1p(data.item_popularity)
        self._pop_lookup = {
            nid: float(p) for nid, p in zip(data.item_ids, self._log_pop, strict=True)
        }
        self.user_factors: np.ndarray  # set by subclass fit()
        self.item_factors: np.ndarray

    def _pop_scores(self, candidates: Sequence[str]) -> np.ndarray:
        return np.array([self._pop_lookup.get(c, 0.0) for c in candidates], dtype=float)

    def score(
        self, user_id: str, history: Sequence[str], candidates: Sequence[str]
    ) -> np.ndarray:
        pop = self._pop_scores(candidates)
        pop_z = _zscore(pop)

        u = self._u_index.get(user_id)
        if u is None:  # cold user: nothing to personalize on, use popularity
            return pop_z

        uvec = self.user_factors[u]
        model = np.full(len(candidates), np.nan, dtype=float)
        for j, c in enumerate(candidates):
            i = self._i_index.get(c)
            if i is not None:
                model[j] = float(uvec @ self.item_factors[i])

        warm = ~np.isnan(model)
        if not warm.any():  # warm user but every candidate is a cold item
            return pop_z

        model_z = _zscore(model, warm)
        return np.where(warm, model_z, pop_z)


class SVDRecommender(_FactorRecommender):
    name = "svd"

    def __init__(self, data: InteractionData, n_factors: int = 100, seed: int = 42):
        super().__init__(data)
        svd = TruncatedSVD(n_components=n_factors, random_state=seed)
        self.user_factors = svd.fit_transform(data.matrix)      # (n_users, k) = U*S
        self.item_factors = svd.components_.T                   # (n_items, k) = V
        self._svd = svd


class ALSRecommender(_FactorRecommender):
    name = "als"

    def __init__(
        self,
        data: InteractionData,
        factors: int = 128,
        regularization: float = 0.01,
        iterations: int = 20,
        alpha: float = 40.0,
        seed: int = 42,
    ):
        super().__init__(data)
        # imported lazily so the baseline import graph doesn't hard-depend on implicit
        from implicit.als import AlternatingLeastSquares
        from threadpoolctl import threadpool_limits

        model = AlternatingLeastSquares(
            factors=factors,
            regularization=regularization,
            iterations=iterations,
            random_state=seed,
        )
        # implicit reads matrix values as confidence; alpha scales binary clicks up.
        # implicit's own BLAS calls fight OpenBLAS's threadpool, so pin it to 1 thread.
        with threadpool_limits(limits=1, user_api="blas"):
            model.fit((data.matrix * alpha).tocsr(), show_progress=False)
        self.user_factors = np.asarray(model.user_factors)
        self.item_factors = np.asarray(model.item_factors)
        self._model = model


def build_baselines(data: InteractionData, cfg: Config | None = None):
    """Convenience factory returning the three fitted baselines."""
    cfg = cfg or get_config()
    from newsrec.models.popularity import PopularityRecommender

    m = cfg["models"]
    return [
        PopularityRecommender(data),
        SVDRecommender(data, n_factors=m["svd"]["n_factors"], seed=cfg.seed),
        ALSRecommender(
            data,
            factors=m["als"]["factors"],
            regularization=m["als"]["regularization"],
            iterations=m["als"]["iterations"],
            alpha=m["als"]["alpha"],
            seed=cfg.seed,
        ),
    ]
