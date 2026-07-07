"""Features for the re-ranking stage.

The two-tower retriever reads content and nothing else, so it is blind to three things that
matter a lot on news: how fresh an article is, how popular it is, and whether it fits what
this particular user has been reading. The re-ranker's whole job is to fold those back in on
top of the retrieval score, so this module turns a (user history, candidate list) into a
small feature matrix built from precomputed tables plus the two-tower score itself.

Features per candidate:
    tt_score       the two-tower retrieval score (the signal we are re-ranking)
    pop_log        log click count in training (popularity prior)
    age_hours      hours between the article's first appearance and the train/dev boundary,
                   a freshness proxy (news decays fast); sentinel for cold articles
    is_cold_item   1 if the article was never seen in training
    cat_match      1 if the article's category appears in the user's history
    cat_frac       share of the user's history in the article's category
    hist_len       how many of the user's history articles we could resolve
    tt_rank_norm   the article's rank by tt_score within this slate, normalized to [0, 1]

A cold article has no click history, so pop_log is 0 and it is the freshest thing there is,
so age_hours is 0 with is_cold_item flagging it. That keeps the freshness/popularity features
meaningful for cold items instead of feeding the ranker an arbitrary sentinel it cannot read.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from newsrec.config import Config, get_config
from newsrec.data.loader import read_processed
from newsrec.features.text import NewsFeatures
from newsrec.models.base import Recommender

FEATURE_NAMES = [
    "tt_score", "pop_log", "age_hours", "is_cold_item",
    "cat_match", "cat_frac", "hist_len", "tt_rank_norm",
]
# a cold article is the freshest possible, so age 0 (is_cold_item marks it as unseen)
_COLD_AGE = 0.0


class RankingFeaturizer:
    """Precomputes popularity/freshness/category tables and builds re-ranker features."""

    def __init__(self, tt_rec: Recommender, feat: NewsFeatures, cfg: Config | None = None):
        cfg = cfg or get_config()
        self.tt = tt_rec
        self.news_cat = {
            nid: int(c) for nid, c in zip(feat.news_ids, feat.category_ids)
        }
        self._build_tables(cfg)

    def _build_tables(self, cfg: Config) -> None:
        beh = read_processed(cfg, "behaviors", "train")
        ex = beh[["time", "impression_news", "impression_labels"]].explode(
            ["impression_news", "impression_labels"]
        )
        ex["impression_labels"] = ex["impression_labels"].astype(int)

        first_seen = ex.groupby("impression_news")["time"].min()
        clicks = ex[ex["impression_labels"] == 1].groupby("impression_news").size()
        train_end = beh["time"].max()

        self.warm = set(first_seen.index)
        self.pop_log = {a: float(np.log1p(c)) for a, c in clicks.items()}
        age = (train_end - first_seen).dt.total_seconds() / 3600.0
        self.age = {a: float(h) for a, h in age.items()}

    @property
    def feature_names(self) -> list[str]:
        return FEATURE_NAMES

    def compute(self, user_id, history, candidates) -> np.ndarray:
        cands = list(candidates)
        n = len(cands)
        tt = np.asarray(self.tt.score(user_id, history, cands), dtype=float)

        pop = np.array([self.pop_log.get(c, 0.0) for c in cands])
        age = np.array([self.age.get(c, _COLD_AGE) for c in cands])
        is_cold = np.array([0.0 if c in self.warm else 1.0 for c in cands])

        hist_cats = [self.news_cat[h] for h in history if h in self.news_cat]
        hc = Counter(hist_cats)
        denom = max(len(hist_cats), 1)
        cand_cat = [self.news_cat.get(c) for c in cands]
        cat_match = np.array([1.0 if hc.get(cc, 0) > 0 else 0.0 for cc in cand_cat])
        cat_frac = np.array([hc.get(cc, 0) / denom for cc in cand_cat])
        hist_len = np.full(n, float(len(hist_cats)))

        order = np.argsort(-tt)
        tt_rank = np.empty(n)
        tt_rank[order] = np.arange(n)
        tt_rank_norm = tt_rank / max(n - 1, 1)

        return np.column_stack(
            [tt, pop, age, is_cold, cat_match, cat_frac, hist_len, tt_rank_norm]
        )
