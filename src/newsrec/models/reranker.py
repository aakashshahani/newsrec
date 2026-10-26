"""LightGBM re-ranker: the second stage of a retrieve-then-rank system.

Retrieval (the two-tower plus FAISS) narrows the catalog to a slate of candidates. This
stage re-orders that slate with a gradient-boosted ranking model trained with LambdaRank,
which optimizes the ordering directly rather than a pointwise score. It sees the two-tower
score plus the freshness, popularity, and category-fit features the content tower cannot
express, which is where the extra ranking quality comes from on news.
"""
from __future__ import annotations

import numpy as np

from newsrec.config import Config, get_config
from newsrec.features.ranking import RankingFeaturizer
from newsrec.models.base import Recommender


class LGBMReranker(Recommender):
    name = "reranker"

    def __init__(self, featurizer: RankingFeaturizer, feature_cols: list[int] | None = None):
        self.f = featurizer
        self.booster = None
        # optional subset of feature columns (used to isolate what each feature contributes)
        self.cols = feature_cols

    def _select(self, X: np.ndarray) -> np.ndarray:
        return X if self.cols is None else X[:, self.cols]

    def _build_training_data(self, behaviors):
        """One group per impression; keep only slates with both a click and a non-click."""
        X_parts, y_parts, groups = [], [], []
        for row in behaviors.itertuples(index=False):
            labels = np.asarray(row.impression_labels, dtype=int)
            if len(labels) == 0 or labels.sum() == 0 or labels.sum() == len(labels):
                continue
            feats = self.f.compute(row.user_id, list(row.history), list(row.impression_news))
            X_parts.append(feats)
            y_parts.append(labels)
            groups.append(len(labels))
        X = self._select(np.vstack(X_parts))
        y = np.concatenate(y_parts)
        return X, y, groups

    def fit(self, behaviors_train, cfg: Config | None = None, verbose: bool = True) -> "LGBMReranker":
        from lightgbm import LGBMRanker

        cfg = cfg or get_config()
        if verbose:
            print("  building re-ranker training features...")
        X, y, groups = self._build_training_data(behaviors_train)
        if verbose:
            print(f"  {X.shape[0]:,} candidate rows across {len(groups):,} impressions")

        self.booster = LGBMRanker(
            objective="lambdarank",
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=50,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=cfg.seed,
            n_jobs=-1,
            verbose=-1,
        )
        self.booster.fit(X, y, group=groups)
        return self

    def feature_importance(self) -> dict[str, float]:
        imp = self.booster.feature_importances_
        total = float(imp.sum()) or 1.0
        # with a column subset the booster only saw those columns, in that order
        names = self.f.feature_names
        if self.cols is not None:
            names = [names[i] for i in self.cols]
        return {n: round(float(v) / total, 4) for n, v in zip(names, imp)}

    def score(self, user_id, history, candidates) -> np.ndarray:
        X = self._select(self.f.compute(user_id, list(history), list(candidates)))
        return self.booster.predict(X)
