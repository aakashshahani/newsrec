"""FAISS approximate-nearest-neighbor index over item vectors.

At serving time we do not want to score a user against all 65k articles one by one. We
build an HNSW index over the item vectors once, then each request pools the user's history
into a query vector and asks the index for the top-k nearest articles by inner product.
HNSW gives near-exact results in well under a millisecond, which is what keeps the API's
p99 in budget. This is candidate generation, the same shape of system Netflix/YouTube run.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from newsrec.config import Config, get_config


@dataclass
class AnnIndex:
    index: faiss.Index          # noqa: F821
    news_ids: np.ndarray          # row i in the index -> this article id
    dim: int

    def search(self, query: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (article_ids, scores) for one or many query vectors.

        FAISS pads with id -1 when it finds fewer than ``top_k`` neighbours (k
        above the index size, or HNSW running out of candidates). Indexing
        ``news_ids`` with -1 would silently return the LAST article, so a single
        query drops the padding; a batch keeps its shape and marks those slots
        with an empty id and a -inf score.
        """
        q = np.ascontiguousarray(query.reshape(-1, self.dim), dtype=np.float32)
        scores, idx = self.index.search(q, top_k)
        valid = idx >= 0
        if query.ndim == 1:
            return self.news_ids[idx[0][valid[0]]], scores[0][valid[0]]
        ids = np.where(valid, self.news_ids[np.where(valid, idx, 0)], "")
        return ids, np.where(valid, scores, -np.inf)


def build_index(
    item_vecs: np.ndarray,
    news_ids: np.ndarray,
    hnsw_m: int = 32,
    ef_construction: int = 200,
    ef_search: int = 64,
) -> AnnIndex:
    import faiss

    dim = item_vecs.shape[1]
    index = faiss.IndexHNSWFlat(dim, hnsw_m, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ef_construction
    index.add(np.ascontiguousarray(item_vecs, dtype=np.float32))
    index.hnsw.efSearch = ef_search
    return AnnIndex(index=index, news_ids=np.asarray(news_ids), dim=dim)


def _paths(cfg: Config) -> tuple[Path, Path]:
    return (
        cfg.paths.artifacts / "ann.faiss",
        cfg.paths.artifacts / "ann_ids.npy",
    )


def save_index(ann: AnnIndex, cfg: Config | None = None) -> Path:
    import faiss

    cfg = cfg or get_config()
    idx_path, ids_path = _paths(cfg)
    faiss.write_index(ann.index, str(idx_path))
    np.save(ids_path, np.asarray(ann.news_ids, dtype=str))
    return idx_path


def load_index(cfg: Config | None = None) -> AnnIndex:
    import faiss

    cfg = cfg or get_config()
    idx_path, ids_path = _paths(cfg)
    index = faiss.read_index(str(idx_path))
    # efSearch is a query-time setting, so config changes apply without a rebuild
    index.hnsw.efSearch = int(cfg["serving"]["ann"]["ef_search"])
    news_ids = np.load(ids_path, allow_pickle=False)
    return AnnIndex(index=index, news_ids=news_ids, dim=index.d)
