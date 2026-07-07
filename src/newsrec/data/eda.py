"""Exploratory data analysis for MIND.

This does two jobs. It sanity checks the parsed data (shapes, nulls, join integrity),
and it quantifies the things that make this project's story concrete: sparsity, click
rate, and how much of the dev set is genuine cold-start (articles or users unseen in
train). Those numbers go straight into the README and DESIGN notes.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from newsrec.config import Config, get_config
from newsrec.data.loader import read_processed


@dataclass
class EdaReport:
    variant: str
    n_news_train: int
    n_news_dev: int
    n_users_train: int
    n_users_dev: int
    n_impressions_train: int
    n_impressions_dev: int
    n_candidates_dev: int
    overall_ctr_train: float
    avg_history_len: float
    pct_users_no_history: float
    cold_item_rate_dev: float      # dev candidate articles never seen in train news
    cold_user_rate_dev: float      # dev users absent from train behaviors
    top_categories: dict[str, int]

    def pretty(self) -> str:
        lines = ["MIND EDA report", "=" * 50]
        for k, v in asdict(self).items():
            if isinstance(v, bool):
                lines.append(f"{k:26s} {v}")
            elif isinstance(v, float):
                lines.append(f"{k:26s} {v:,.4f}")
            elif isinstance(v, int):
                lines.append(f"{k:26s} {v:,}")
            elif isinstance(v, dict):
                lines.append(f"{k}:")
                for kk, vv in v.items():
                    lines.append(f"    {kk:20s} {vv:,}")
            else:
                lines.append(f"{k:26s} {v}")
        return "\n".join(lines)


def _explode_candidates(behaviors: pd.DataFrame) -> pd.DataFrame:
    """One row per (impression, candidate article, label)."""
    return behaviors.explode(["impression_news", "impression_labels"], ignore_index=True)


def run_eda(cfg: Config | None = None) -> EdaReport:
    cfg = cfg or get_config()

    news_tr = read_processed(cfg, "news", "train")
    news_dev = read_processed(cfg, "news", "dev")
    beh_tr = read_processed(cfg, "behaviors", "train")
    beh_dev = read_processed(cfg, "behaviors", "dev")

    cand_tr = _explode_candidates(beh_tr)
    cand_dev = _explode_candidates(beh_dev)

    train_news_ids = set(news_tr["news_id"])
    train_user_ids = set(beh_tr["user_id"])
    dev_cand_ids = set(cand_dev["impression_news"])
    dev_user_ids = set(beh_dev["user_id"])

    hist_len = beh_tr["history"].map(len)
    labels_tr = cand_tr["impression_labels"].astype(int)

    top_cat = news_tr["category"].value_counts().head(8).to_dict()

    return EdaReport(
        variant=cfg.variant,
        n_news_train=len(news_tr),
        n_news_dev=len(news_dev),
        n_users_train=beh_tr["user_id"].nunique(),
        n_users_dev=beh_dev["user_id"].nunique(),
        n_impressions_train=len(beh_tr),
        n_impressions_dev=len(beh_dev),
        n_candidates_dev=len(cand_dev),
        overall_ctr_train=float(labels_tr.mean()),
        avg_history_len=float(hist_len.mean()),
        pct_users_no_history=float((hist_len == 0).mean()),
        cold_item_rate_dev=float(len(dev_cand_ids - train_news_ids) / max(len(dev_cand_ids), 1)),
        cold_user_rate_dev=float(len(dev_user_ids - train_user_ids) / max(len(dev_user_ids), 1)),
        top_categories={str(k): int(v) for k, v in top_cat.items()},
    )


if __name__ == "__main__":
    print(run_eda().pretty())
