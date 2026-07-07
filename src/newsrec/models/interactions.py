"""Build the user-item interaction matrix the matrix-factorization models train on.

A "click" for user u on article i means i appeared in u's history at some point, or u
clicked i in a training impression. We collapse everything to a binary user-by-item
sparse matrix (distinct clicks), which is what SVD and ALS consume. Item popularity falls
out as the column sums, so the popularity baseline and the cold-start fallback stay
consistent with the same definition of a click.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from newsrec.config import Config, get_config
from newsrec.data.loader import read_processed


@dataclass
class InteractionData:
    user_ids: np.ndarray             # index -> user_id
    item_ids: np.ndarray             # index -> news_id
    u_index: dict[str, int]
    i_index: dict[str, int]
    matrix: csr_matrix               # (n_users, n_items) binary
    item_popularity: np.ndarray      # (n_items,) distinct-user click counts

    @property
    def n_users(self) -> int:
        return len(self.user_ids)

    @property
    def n_items(self) -> int:
        return len(self.item_ids)


def build_interactions(cfg: Config | None = None) -> InteractionData:
    cfg = cfg or get_config()
    beh = read_processed(cfg, "behaviors", "train")

    # distinct clicked items per user: history entries + clicked impressions
    clicks: dict[str, set[str]] = {}
    for row in beh.itertuples(index=False):
        s = clicks.setdefault(row.user_id, set())
        s.update(row.history)
        for nid, lab in zip(row.impression_news, row.impression_labels):
            if lab == 1:
                s.add(nid)

    user_ids = np.array(sorted(clicks.keys()))
    u_index = {u: i for i, u in enumerate(user_ids)}

    all_items = sorted({nid for s in clicks.values() for nid in s})
    item_ids = np.array(all_items)
    i_index = {n: i for i, n in enumerate(item_ids)}

    rows, cols = [], []
    for u, items in clicks.items():
        ui = u_index[u]
        for nid in items:
            rows.append(ui)
            cols.append(i_index[nid])
    data = np.ones(len(rows), dtype=np.float32)
    matrix = csr_matrix((data, (rows, cols)), shape=(len(user_ids), len(item_ids)))

    item_popularity = np.asarray(matrix.sum(axis=0)).ravel()
    return InteractionData(user_ids, item_ids, u_index, i_index, matrix, item_popularity)
