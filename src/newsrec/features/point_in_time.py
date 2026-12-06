"""Point-in-time ranking features, and the leaky ones they replace.

The first re-ranker computed popularity and age once, over the whole training log, and
attached the same numbers to every training row. That leaks the label: a training row's
popularity count includes the very click it is trying to predict, so in training "popular"
partly *means* "clicked here", and the ranker learns to trust a feature that can never be
that good on data it hasn't seen. Its age feature had the same flaw in a milder form: one
constant per article ("hours until the end of training") instead of the article's age when
it was actually shown.

Here every feature is computed as of the impression's own timestamp, from impressions
strictly earlier than it:

    pop_log       log(1 + clicks on the article in earlier impressions)
    age_hours     hours since the article was first shown, at this impression's time
    is_cold_item  1 if the article had never been shown before this impression

``history`` chooses which logs count as "earlier":

    "frozen"  training log only. Dev rows see the training window's final counts, as a
              feature store refreshed nightly would.
    "live"    training and dev logs. Dev rows also see clicks from earlier dev
              impressions, as a streaming counter would. Only earlier impressions'
              outcomes are used, which a production system would already have logged.

``history="leaky"`` rebuilds the original features, kept only so the ablation can show the
difference.

The time-free features (two-tower score, category fit, history length, rank in slate) are
the same in every mode.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from newsrec.features.text import NewsFeatures
from newsrec.models.base import Recommender

FEATURE_NAMES = [
    "tt_score", "pop_log", "age_hours", "is_cold_item",
    "cat_match", "cat_frac", "hist_len", "tt_rank_norm",
]
HISTORIES = ("leaky", "frozen", "live")


def explode(behaviors: pd.DataFrame, split: str) -> pd.DataFrame:
    """One row per (impression, candidate) in slate order."""
    cols = ["impression_id", "user_id", "time", "impression_news", "impression_labels"]
    ex = behaviors[cols].explode(
        ["impression_news", "impression_labels"]
    )
    ex = ex.dropna(subset=["impression_news"]).rename(
        columns={"impression_news": "news_id", "impression_labels": "label"}
    )
    ex["label"] = ex["label"].astype(np.int8)
    ex["split"] = split
    return ex.reset_index(drop=True)


def _counts_before(log: pd.DataFrame) -> pd.DataFrame:
    """Per (article, timestamp): clicks and showings strictly before that timestamp,
    and when the article was first shown in ``log``."""
    agg = (
        log.groupby(["news_id", "time"], sort=False)
        .agg(clicks=("label", "sum"), shows=("label", "size"))
        .reset_index()
        .sort_values(["news_id", "time"], kind="stable")
    )
    g = agg.groupby("news_id", sort=False)
    # cumsum minus the row itself = everything strictly earlier (ties share a row)
    agg["clicks_before"] = g["clicks"].cumsum() - agg["clicks"]
    agg["shows_before"] = g["shows"].cumsum() - agg["shows"]
    agg["first_seen"] = g["time"].transform("min")
    return agg[["news_id", "time", "clicks_before", "shows_before", "first_seen"]]


def time_features(rows: pd.DataFrame, train_log: pd.DataFrame, history: str) -> pd.DataFrame:
    """pop_log, age_hours and is_cold_item for ``rows`` (an exploded frame) under ``history``."""
    if history not in HISTORIES:
        raise ValueError(f"history must be one of {HISTORIES}")
    train_end = train_log["time"].max()
    totals = train_log.groupby("news_id").agg(
        clicks=("label", "sum"), first_seen=("time", "min")
    )

    if history == "leaky":
        # the original: training-window totals and a constant age, for every row
        t = totals.reindex(rows["news_id"])
        seen = t["first_seen"].notna().to_numpy()
        pop = np.log1p(t["clicks"].fillna(0).to_numpy())
        age = ((train_end - t["first_seen"]).dt.total_seconds() / 3600).fillna(0).to_numpy()
        return pd.DataFrame(
            {"pop_log": pop, "age_hours": age, "is_cold_item": (~seen).astype(float)}
        )

    log = train_log if history == "frozen" else pd.concat([train_log, rows[rows["split"] == "dev"]])
    before = _counts_before(log)
    out = rows[["news_id", "time"]].merge(before, on=["news_id", "time"], how="left")

    if history == "frozen":
        # dev rows aren't in the training log: they see its final totals
        dev = (rows["split"] == "dev").to_numpy()
        t = totals.reindex(rows.loc[dev, "news_id"])
        out.loc[dev, "clicks_before"] = t["clicks"].fillna(0).to_numpy()
        out.loc[dev, "shows_before"] = np.where(t["first_seen"].notna(), 1, 0)
        out.loc[dev, "first_seen"] = t["first_seen"].to_numpy()

    shown = out["shows_before"].fillna(0).to_numpy() > 0
    age = (rows["time"].to_numpy() - out["first_seen"].to_numpy()) / np.timedelta64(1, "h")
    age = np.where(shown, np.nan_to_num(age), 0.0)
    return pd.DataFrame({
        "pop_log": np.log1p(out["clicks_before"].fillna(0).to_numpy()),
        "age_hours": age,
        "is_cold_item": (~shown).astype(float),
    })


def static_features(behaviors: pd.DataFrame, scorer: Recommender, feat: NewsFeatures) -> np.ndarray:
    """tt_score, cat_match, cat_frac, hist_len, tt_rank_norm per candidate, in slate order."""
    news_cat = dict(zip(feat.news_ids, feat.category_ids.tolist(), strict=True))
    parts = []
    for row in behaviors.itertuples(index=False):
        cands = list(row.impression_news)
        n = len(cands)
        if n == 0:
            continue
        tt = np.asarray(scorer.score(row.user_id, list(row.history), cands), dtype=float)
        hist_cats = [news_cat[h] for h in row.history if h in news_cat]
        hc = Counter(hist_cats)
        denom = max(len(hist_cats), 1)
        cc = [news_cat.get(c) for c in cands]
        rank = np.empty(n)
        rank[np.argsort(-tt)] = np.arange(n)
        parts.append(np.column_stack([
            tt,
            [1.0 if hc.get(c, 0) else 0.0 for c in cc],
            [hc.get(c, 0) / denom for c in cc],
            np.full(n, float(len(hist_cats))),
            rank / max(n - 1, 1),
        ]))
    return np.vstack(parts)


def assemble(static: np.ndarray, timed: pd.DataFrame) -> np.ndarray:
    """Columns in FEATURE_NAMES order."""
    tt, cat_match, cat_frac, hist_len, rank = static.T
    return np.column_stack([
        tt, timed["pop_log"], timed["age_hours"], timed["is_cold_item"],
        cat_match, cat_frac, hist_len, rank,
    ])
