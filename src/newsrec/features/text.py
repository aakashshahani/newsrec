"""Content features for every article: a text embedding plus a category id.

We embed title + abstract with a small sentence-transformer once, for the union of train
and dev articles, and cache the result. This table is what makes cold-start solvable: an
article the collaborative models never saw still has text, so the item tower can embed it.

Output (artifacts/news_features.npz):
    news_ids     (N,)        string article ids
    embeddings   (N, D)      float32 sentence embeddings
    category_ids (N,)        int category index into ``categories``
    categories   (C,)        the sorted category vocab, position = id
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from newsrec.config import Config, get_config
from newsrec.data.loader import read_processed


@dataclass
class NewsFeatures:
    news_ids: np.ndarray
    embeddings: np.ndarray            # (N, D) float32
    category_ids: np.ndarray          # (N,) int
    categories: np.ndarray            # (C,) vocab
    id_index: dict[str, int]

    @property
    def dim(self) -> int:
        return self.embeddings.shape[1]

    @property
    def n_categories(self) -> int:
        return len(self.categories)


def _all_news(cfg: Config) -> pd.DataFrame:
    """Union of train and dev news, deduped on news_id (dev has unseen articles)."""
    frames = [read_processed(cfg, "news", s) for s in cfg.download_urls()]
    news = pd.concat(frames, ignore_index=True).drop_duplicates("news_id")
    return news.reset_index(drop=True)


def build_news_features(cfg: Config | None = None, force: bool = False) -> Path:
    cfg = cfg or get_config()
    out = cfg.paths.artifacts / "news_features.npz"
    if out.exists() and not force:
        print(f"  cached: {out.name}")
        return out

    from sentence_transformers import SentenceTransformer

    news = _all_news(cfg)
    fields = cfg["features"]["text_fields"]
    text = news[fields[0]].fillna("")
    for f in fields[1:]:
        text = text + ". " + news[f].fillna("")

    model = SentenceTransformer(cfg["features"]["text_model"])
    emb = model.encode(
        text.tolist(),
        batch_size=cfg["features"]["batch_size"],
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,     # cosine == dot; helps FAISS inner-product later
    ).astype(np.float32)

    categories = np.array(sorted(news["category"].fillna("unknown").unique()))
    cat_to_id = {c: i for i, c in enumerate(categories)}
    category_ids = news["category"].fillna("unknown").map(cat_to_id).to_numpy(dtype=np.int64)

    np.savez(
        out,
        news_ids=news["news_id"].to_numpy(dtype=str),
        embeddings=emb,
        category_ids=category_ids,
        categories=categories,
    )
    print(f"  wrote:  {out.name}  ({len(news):,} articles, dim={emb.shape[1]})")
    return out


def load_news_features(cfg: Config | None = None) -> NewsFeatures:
    cfg = cfg or get_config()
    path = cfg.paths.artifacts / "news_features.npz"
    if not path.exists():
        build_news_features(cfg)
    z = np.load(path, allow_pickle=False)
    news_ids = z["news_ids"]
    id_index = {nid: i for i, nid in enumerate(news_ids)}
    return NewsFeatures(
        news_ids=news_ids,
        embeddings=z["embeddings"],
        category_ids=z["category_ids"],
        categories=z["categories"],
        id_index=id_index,
    )


if __name__ == "__main__":
    build_news_features()
