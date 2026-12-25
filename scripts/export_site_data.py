"""Export what the static site needs to run the real two-tower in the browser.

The site recommends from a sample of the 5,369 articles MIND's dev day (15 Nov 2019)
actually showed readers: MIND's terms allow public demonstrations but not passing the
dataset on, so only a small part of it leaves this machine. It needs their item vectors,
the user tower's attention weights, titles and categories, and the offline results.
Everything comes from the trained artifacts; nothing is retyped.

Also writes check.json: the Python scorer's top 10 for a fixed reading history, so the
browser's implementation can be checked against it.

    python scripts/export_site_data.py            # -> site/data/
"""
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from newsrec.config import get_config
from newsrec.data.loader import read_processed
from newsrec.models.two_tower_scorer import TwoTowerScorer, top_k

MENU_CATEGORIES = [
    "news", "sports", "finance", "lifestyle", "foodanddrink", "travel",
    "health", "autos", "weather", "entertainment", "music", "movies",
]
PER_CATEGORY = 4
SAMPLE = 600  # drawn at random (fixed seed) from the day's articles, besides the menu


def main(out_dir: str = "site/data") -> None:
    cfg = get_config()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    art = cfg.paths.artifacts

    scorer = TwoTowerScorer.from_bundle(art / "two_tower_bundle.npz")
    tr = read_processed(cfg, "behaviors", "train")
    dev = read_processed(cfg, "behaviors", "dev")
    news = pd.concat(
        [read_processed(cfg, "news", s) for s in cfg.download_urls()], ignore_index=True
    ).drop_duplicates("news_id").set_index("news_id")

    # the day's catalog: every article shown in a dev impression, in a stable order
    pool = sorted({n for slate in dev["impression_news"] for n in slate})
    seen_in_train = {n for slate in tr["impression_news"] for n in slate}
    seen_in_train |= {n for h in tr["history"] for n in h}

    ex = dev[["impression_news", "impression_labels"]].explode(
        ["impression_news", "impression_labels"]
    )
    clicks = ex[ex["impression_labels"].astype(int) == 1].groupby("impression_news").size()

    # the headline menu: each category's most-clicked articles that day
    by_clicks = clicks.sort_values(ascending=False).index
    menu_ids = []
    for cat in MENU_CATEGORIES:
        menu_ids += [n for n in by_clicks if news.at[n, "category"] == cat][:PER_CATEGORY]

    day = len(pool)
    drawn = np.random.default_rng(0).choice(day, min(SAMPLE, day), replace=False)
    pool = sorted({pool[i] for i in drawn} | set(menu_ids))
    pos = {n: i for i, n in enumerate(pool)}
    menu = [pos[n] for n in menu_ids]
    vecs = scorer.item_vecs[[scorer.id_index[n] for n in pool]].astype("<f4")

    catalog = {
        "ids": pool,
        "titles": [str(news.at[n, "title"]) for n in pool],
        "categories": [str(news.at[n, "category"]) for n in pool],
        "cold": [0 if n in seen_in_train else 1 for n in pool],
        "menu": menu,
    }
    (out / "catalog.json").write_text(json.dumps(catalog, separators=(",", ":")))
    (out / "vectors.bin").write_bytes(vecs.tobytes())
    model = {
        "dim": int(vecs.shape[1]),
        "Wp": scorer._Wp.astype(float).round(6).ravel().tolist(),
        "bp": scorer._bp.astype(float).round(6).tolist(),
        "q": scorer._q.astype(float).round(6).tolist(),
        # the service's cold-start query: the mean of every item vector
        "mean": scorer.item_vecs.mean(axis=0).astype(float).round(6).tolist(),
    }
    (out / "model.json").write_text(json.dumps(model, separators=(",", ":")))

    def load(name):
        p = art / name
        return json.loads(p.read_text()) if p.exists() else None

    results = {
        "leaderboard": load("results.json"),
        "reranker_ablation": load("reranker_ablation.json"),
        "hybrid_holdout": load("hybrid_holdout.json"),
        "ab": load("ab_results.json"),
        "eda": load("eda_report.json"),
        "latency": load("latency.json"),
        "catalog": {"articles": len(pool), "day": day,
                    "cold_share": round(float(np.mean(catalog["cold"])), 3)},
    }
    (out / "results.json").write_text(json.dumps(results, indent=1))

    history = [pool[i] for i in menu[:3]]
    u = scorer._user_vector(history)
    scores = vecs @ u
    # pool is sorted by id, so top_k's tie-break by index is a tie-break by id
    order = top_k(scores, 10, skip=[pool.index(n) for n in history])
    check = {"history": history, "top10": [pool[i] for i in order],
             "scores": [round(float(scores[i]), 5) for i in order]}
    (out / "check.json").write_text(json.dumps(check, indent=1))
    print(f"{len(pool):,} of {day:,} articles ({results['catalog']['cold_share']:.1%} cold), "
          f"{len(menu)} menu headlines, vectors {vecs.nbytes / 1e6:.1f} MB -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
