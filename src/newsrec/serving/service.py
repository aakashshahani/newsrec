"""The recommendation service: history in, ranked articles out, with explanations.

This is the logic behind the API, kept free of any web framework so it can be unit tested
and reused by the Streamlit dashboard. A request pools the user's click history into a
query vector with the trained two-tower user encoder, retrieves candidates from the FAISS
index, drops articles the user already read, and returns the top-k with a plain-language
reason. Per-request latency is tracked so the API can report p50/p99.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

from newsrec.config import Config, get_config
from newsrec.data.loader import read_processed
from newsrec.models.two_tower_scorer import TwoTowerScorer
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
    frames = [read_processed(cfg, "news", s) for s in cfg.download_urls()]
    news = pd.concat(frames, ignore_index=True).drop_duplicates("news_id")
    return {
        r.news_id: (r.title, r.category)
        for r in news.itertuples(index=False)
    }


class RecommenderService:
    def __init__(self, cfg: Config | None = None):
        cfg = cfg or get_config()
        self.cfg = cfg
        self.rec = TwoTowerScorer.from_bundle(
            cfg.paths.artifacts / "two_tower_bundle.npz"
        )
        self.ann: AnnIndex = load_index(cfg)
        self.meta = _news_metadata(cfg)
        self._pop_default = self._popular_fallback()
        self._init_runtime_state(int(cfg["serving"]["api"]["cache_size"]))

    def _init_runtime_state(self, cache_size: int = 10000) -> None:
        # Time to compute an answer; cache hits are not in here, or they would flatter the
        # percentiles.
        self._latencies: deque[float] = deque(maxlen=5000)
        # LRU response cache keyed by (history, top_k). Hand-rolled rather than
        # functools.lru_cache so a response can report whether it was actually a
        # hit, and so the cache doesn't pin `self` through the method.
        self._cache: OrderedDict[tuple[tuple[str, ...], int], RecommendResponse] = OrderedDict()
        self._cache_max = cache_size
        self._cache_lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    # -- cold-start fallback: articles nearest the average article ------------------
    def _popular_fallback(self) -> np.ndarray:
        # Without history there's nothing to personalize on, so query with the mean item
        # vector: it retrieves broadly typical articles. This is a content prior, not a
        # popularity count (popularity from the training window is stale by serving time).
        return self.rec.item_vecs.mean(axis=0)

    def _explain(self, art_id: str, history: tuple[str, ...]) -> str:
        rows = [self.rec.id_index[h] for h in history]
        a = self.rec.id_index.get(art_id)
        if a is None or not rows:
            return "A broad pick to start with (no reading history yet)"
        av = self.rec.item_vecs[a]
        hv = self.rec.item_vecs[rows]
        sims = hv @ av / (np.linalg.norm(hv, axis=1) * np.linalg.norm(av) + 1e-8)
        best = rows[int(np.argmax(sims))]
        best_id = self.rec.news_ids[best]
        title = self.meta.get(best_id, ("an article you read", ""))[0]
        return f"Because you read: {title}"

    def _recommend(
        self, history: tuple[str, ...], top_k: int, from_cache: bool
    ) -> RecommendResponse:
        t0 = time.perf_counter()
        cold = len(history) == 0
        query = self._pop_default if cold else self.rec._user_vector(list(history))

        # over-fetch so we can drop already-seen articles and still fill top_k
        ids, scores = self.ann.search(query, top_k + len(history) + 5)
        seen = set(history)
        items: list[Recommendation] = []
        for nid, sc in zip(ids, scores, strict=True):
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

    def recommend(
        self, history: list[str], top_k: int = 10, use_cache: bool = True
    ) -> RecommendResponse:
        # Ids we don't know change nothing, so they are left out: made-up histories would
        # otherwise fill the cache with up to 90 KB each.
        history_key = tuple(h for h in history if h in self.rec.id_index)
        if not use_cache:
            return self._recommend(history_key, top_k, from_cache=False)
        key = (history_key, top_k)
        t0 = time.perf_counter()
        with self._cache_lock:
            resp = self._cache.get(key)
            if resp is not None:
                self._cache.move_to_end(key)
                self._hits += 1
        if resp is not None:
            # a copy flagged as a hit; the cached object itself stays untouched
            # and with this call's own time, not the time the first answer took to compute
            latency = (time.perf_counter() - t0) * 1000
            return RecommendResponse(resp.items, latency, resp.cold_start, True)
        resp = self._recommend(history_key, top_k, from_cache=False)
        with self._cache_lock:
            self._misses += 1
            self._cache[key] = resp
            if len(self._cache) > self._cache_max:
                self._cache.popitem(last=False)
        return resp

    def cache_stats(self) -> dict[str, int]:
        with self._cache_lock:
            return {"hits": self._hits, "misses": self._misses, "size": len(self._cache)}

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
