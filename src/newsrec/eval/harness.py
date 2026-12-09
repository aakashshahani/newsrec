"""Evaluate a Recommender on MIND dev impressions.

Loops over every dev impression, asks the model to score its candidates, and accumulates
MIND's official metrics plus catalog coverage (the share of shown articles that ever reach
a top-10; it measures spread, not quality, and a random ranker scores high on it).
Returns a plain dict so results are easy to log, table-ify, and diff across models.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from tqdm import tqdm

from newsrec.eval.metrics import auc_score, mrr_score, ndcg_score
from newsrec.models.base import Recommender


@dataclass
class EvalResult:
    model: str
    auc: float
    mrr: float
    ndcg: dict[int, float] = field(default_factory=dict)
    coverage: float = 0.0
    n_impressions: int = 0
    seconds: float = 0.0

    def as_row(self) -> dict[str, float | str]:
        row: dict[str, float | str] = {
            "model": self.model,
            "auc": round(self.auc, 4),
            "mrr": round(self.mrr, 4),
        }
        for k, v in sorted(self.ndcg.items()):
            row[f"ndcg@{k}"] = round(v, 4)
        row["coverage"] = round(self.coverage, 4)
        row["impr/s"] = round(self.n_impressions / self.seconds, 1) if self.seconds else 0.0
        return row

    def pretty(self) -> str:
        parts = [f"{self.model:20s}", f"AUC={self.auc:.4f}", f"MRR={self.mrr:.4f}"]
        parts += [f"nDCG@{k}={v:.4f}" for k, v in sorted(self.ndcg.items())]
        parts += [f"cov={self.coverage:.3f}", f"({self.n_impressions:,} impr, {self.seconds:.1f}s)"]
        return "  ".join(parts)


def evaluate(
    rec: Recommender,
    behaviors_dev: pd.DataFrame,
    k_values: tuple[int, ...] = (5, 10),
    coverage_k: int = 10,
    limit: int | None = None,
) -> EvalResult:
    aucs: list[float] = []
    mrrs: list[float] = []
    ndcgs: dict[int, list[float]] = {k: [] for k in k_values}
    recommended: set[str] = set()
    catalog: set[str] = set()

    df = behaviors_dev if limit is None else behaviors_dev.head(limit)
    t0 = time.perf_counter()
    for row in tqdm(df.itertuples(index=False), total=len(df), desc=f"eval {rec.name}"):
        cands = np.asarray(row.impression_news)
        labels = np.asarray(row.impression_labels, dtype=int)
        if len(cands) == 0:
            continue
        catalog.update(cands.tolist())

        scores = rec.score(row.user_id, list(row.history), list(cands))
        scores = np.asarray(scores, dtype=float)

        a = auc_score(labels, scores)
        if not np.isnan(a):
            aucs.append(a)
        mrrs.append(mrr_score(labels, scores))
        for k in k_values:
            ndcgs[k].append(ndcg_score(labels, scores, k))

        top = np.argsort(scores)[::-1][:coverage_k]
        recommended.update(cands[top].tolist())

    seconds = time.perf_counter() - t0
    return EvalResult(
        model=rec.name,
        auc=float(np.mean(aucs)) if aucs else float("nan"),
        mrr=float(np.mean(mrrs)) if mrrs else float("nan"),
        ndcg={k: float(np.mean(v)) for k, v in ndcgs.items()},
        coverage=len(recommended) / max(len(catalog), 1),
        n_impressions=len(mrrs),
        seconds=seconds,
    )
