"""Parse raw MIND TSVs into clean, typed DataFrames and cache them as Parquet.

MIND format (tab separated, no header):

  news.tsv       news_id, category, subcategory, title, abstract, url,
                 title_entities(json), abstract_entities(json)

  behaviors.tsv  impression_id, user_id, time, history, impressions
                   history      = space separated news_ids clicked before (may be empty)
                   impressions  = space separated "newsID-label"
                                  (1 = clicked, 0 = shown, not clicked)

We keep the columns we actually model on, parse history/impressions into list columns,
and write one Parquet per table per split so downstream steps load in a fraction of a second.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from newsrec.config import Config, get_config
from newsrec.data.download import download_mind

NEWS_COLS = [
    "news_id", "category", "subcategory", "title", "abstract",
    "url", "title_entities", "abstract_entities",
]
BEHAVIOR_COLS = ["impression_id", "user_id", "time", "history", "impressions"]


def _split_dir(cfg: Config, split: str) -> Path:
    return cfg.paths.raw / f"MIND{cfg.variant}_{split}"


def _parse_impressions(cell: str) -> tuple[list[str], list[int]]:
    """'N1-0 N2-1' -> (['N1','N2'], [0,1])."""
    if not isinstance(cell, str) or not cell:
        return [], []
    ids, labels = [], []
    for tok in cell.split():
        nid, _, lab = tok.rpartition("-")
        ids.append(nid)
        labels.append(int(lab))
    return ids, labels


def load_news(cfg: Config, split: str) -> pd.DataFrame:
    df = pd.read_csv(
        _split_dir(cfg, split) / "news.tsv",
        sep="\t", header=None, names=NEWS_COLS, quoting=3,  # QUOTE_NONE: titles have quotes
    )
    df["abstract"] = df["abstract"].fillna("")
    df["title"] = df["title"].fillna("")
    return df


def load_behaviors(cfg: Config, split: str) -> pd.DataFrame:
    df = pd.read_csv(
        _split_dir(cfg, split) / "behaviors.tsv",
        sep="\t", header=None, names=BEHAVIOR_COLS, quoting=3,
    )
    df["time"] = pd.to_datetime(df["time"], format="%m/%d/%Y %I:%M:%S %p")
    df["history"] = df["history"].fillna("").apply(lambda s: s.split() if s else [])
    parsed = df["impressions"].apply(_parse_impressions)
    df["impression_news"] = parsed.apply(lambda t: t[0])
    df["impression_labels"] = parsed.apply(lambda t: t[1])
    return df.drop(columns=["impressions"])


def _processed_path(cfg: Config, table: str, split: str) -> Path:
    return cfg.paths.processed / f"{table}_{cfg.variant}_{split}.parquet"


def build_processed(cfg: Config | None = None, force: bool = False) -> dict[str, Path]:
    """Ensure raw data exists, then parse and cache Parquet for every split.

    Returns the paths written. Re-runs are skipped unless force=True.
    """
    cfg = cfg or get_config()
    cfg.paths.ensure()
    download_mind(cfg)

    written: dict[str, Path] = {}
    for split in cfg.download_urls():
        for table, loader in (("news", load_news), ("behaviors", load_behaviors)):
            out = _processed_path(cfg, table, split)
            if out.exists() and not force:
                print(f"  cached: {out.name}")
            else:
                df = loader(cfg, split)
                df.to_parquet(out, index=False)
                print(f"  wrote:  {out.name}  ({len(df):,} rows)")
            written[f"{table}_{split}"] = out
    return written


def read_processed(cfg: Config, table: str, split: str) -> pd.DataFrame:
    return pd.read_parquet(_processed_path(cfg, table, split))


if __name__ == "__main__":
    for name, path in build_processed().items():
        print(f"{name}: {path}")
