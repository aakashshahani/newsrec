"""The recommendation service: history in, ranked articles out, with explanations.

This is the logic behind the API, kept free of any web framework so it can be unit tested
and reused by the Streamlit dashboard. A request pools the user's click history into a
query vector with the trained two-tower user encoder, retrieves candidates from the FAISS
index, drops articles the user already read, and returns the top-k with a plain-language
reason. Per-request latency is tracked so the API can report p50/p99.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd

from newsrec.config import Config, get_config
from newsrec.data.loader import read_processed
from newsrec.models.two_tower import TwoTowerRecommender
from newsrec.serving.ann import AnnIndex, load_index


@dataclass
class Recommendation:
    news_id: str
    title: str
    category: str
    score: float
    reason: str


@dataclass
class RecommendResponse:
    items: list[Recommendation]
    latency_ms: float
    cold_start: bool                       # True when we had no usable history
    served_from_cache: bool = False


def _news_metadata(cfg: Config) -> dict[str, tuple[str, str]]:
    frames = [read_processed(cfg, "news", s) for s in cfg.download_urls().keys()]
    news = pd.concat(frames, ignore_index=True).drop_duplicates("news_id")
    return {
        r.news_id: (r.title, r.category)
        for r in news.itertuples(index=False)
    }


class RecommenderService:
    def __init__(self, cfg: Config | None = None):
        cfg = cfg or get_config()
        self.cfg = cfg
        self.rec = TwoTowerRecommender.from_bundle(
            cfg.paths.artifacts / "two_tower_bundle.npz"
        )
        self.ann: AnnIndex = load_index(cfg)
        self.meta = _news_metadata(cfg)
        self._pop_default = self._popular_fallback()
        self._latencies: deque[float] = deque(maxlen=5000)

    # -- cold-start fallback: most "central" articles by index popularity proxy ----
    def _popular_fallback(self) -> np.ndarray:
        # without history we retrieve near the mean item vector (broadly typical news)
        return self.rec.item_vecs.mean(axis=0)

    def _explain(self, art_id: str, history: tuple[str, ...]) -> str:
        rows = [self.rec.id_index[h] for h in history if h in self.rec.id_index]
        a = self.rec.id_index.get(art_id)
        if a is None or not rows:
            return "Popular right now"
        av = self.rec.item_vecs[a]
        hv = self.rec.item_vecs[rows]
        sims = hv @ av / (np.linalg.norm(hv, axis=1) * np.linalg.norm(av) + 1e-8)
        best = rows[int(np.argmax(sims))]
        best_id = self.rec.news_ids[best]
        title = self.meta.get(best_id, ("an article you read", ""))[0]
        return f"Because you read: {title}"

    @lru_cache(maxsize=10000)
    def _recommend_cached(self, history: tuple[str, ...], top_k: int) -> RecommendResponse:
        return self._recommend(history, top_k, from_cache=False)

    def _recommend(
        self, history: tuple[str, ...], top_k: int, from_cache: bool
    ) -> RecommendResponse:
        t0 = time.perf_counter()
        usable = [h for h in history if h in self.rec.id_index]
        cold = len(usable) == 0
        query = self._pop_default if cold else self.rec._user_vector(usable)

        # over-fetch so we can drop already-seen articles and still fill top_k
        ids, scores = self.ann.search(query, top_k + len(usable) + 5)
        seen = set(history)
        items: list[Recommendation] = []
        for nid, sc in zip(ids, scores):
            if nid in seen:
                continue
            title, cat = self.meta.get(nid, (nid, "unknown"))
            items.append(Recommendation(nid, title, cat, float(sc),
                                        self._explain(nid, history)))
            if len(items) == top_k:
                break

        latency = (time.perf_counter() - t0) * 1000
        self._latencies.append(latency)
        return RecommendResponse(items, round(latency, 3), cold, from_cache)

    def recommend(self, history: list[str], top_k: int = 10, use_cache: bool = True) -> RecommendResponse:
        key = tuple(history)
        if use_cache:
            resp = self._recommend_cached(key, top_k)
            # report a fresh cache hit without mutating the cached object
            return RecommendResponse(resp.items, resp.latency_ms, resp.cold_start, True)
        return self._recommend(key, top_k, from_cache=False)

    def latency_percentiles(self) -> dict[str, float]:
        if not self._latencies:
            return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "n": 0}
        arr = np.array(self._latencies)
        return {
            "p50": round(float(np.percentile(arr, 50)), 3),
            "p95": round(float(np.percentile(arr, 95)), 3),
            "p99": round(float(np.percentile(arr, 99)), 3),
            "n": len(arr),
        }
