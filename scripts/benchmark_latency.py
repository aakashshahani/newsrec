"""Measure real serving latency: many distinct users, cache off, report p50/p95/p99,
and how much of the exact top 10 the approximate (HNSW) index returns at several
efSearch settings, next to the time of an exact numpy scan.

Cache hits would flatter the numbers, so every request here uses a different dev user with
caching disabled. This is the latency figure that goes in the README. The numbers depend on
the machine, so latency.json records which one.

    python scripts/benchmark_latency.py      # -> artifacts/latency.json, under a minute
"""
import argparse
import json
import os
import platform
import time

import _bootstrap  # noqa: F401
import faiss
import numpy as np

from newsrec.config import get_config
from newsrec.data.loader import read_processed
from newsrec.serving.service import RecommenderService


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000, help="number of distinct users")
    ap.add_argument("--top-k", type=int, default=10)
    args = ap.parse_args()

    cfg = get_config()
    svc = RecommenderService()

    beh = read_processed(cfg, "behaviors", "dev")
    # one request per distinct user, so no two requests share a history
    beh = beh[beh["history"].map(len) >= 3].drop_duplicates("user_id")
    beh = beh.sample(min(args.n, len(beh)), random_state=cfg.seed)

    # warm up (jit caches, page-ins) then measure
    for row in beh.head(50).itertuples(index=False):
        svc.recommend(list(row.history), top_k=args.top_k, use_cache=False)
    svc._latencies.clear()

    for row in beh.itertuples(index=False):
        svc.recommend(list(row.history), top_k=args.top_k, use_cache=False)

    pct = svc.latency_percentiles()
    arr = np.array(svc._latencies)
    print(f"requests: {len(arr):,}   top_k={args.top_k}")
    print(f"mean : {arr.mean():.3f} ms")
    print(f"p50  : {pct['p50']:.3f} ms")
    print(f"p95  : {pct['p95']:.3f} ms")
    print(f"p99  : {pct['p99']:.3f} ms")

    # HNSW is approximate: how much of the exact top 10 does it return for these users,
    # and what does each efSearch cost per query (one query at a time, like serving)?
    queries = np.stack([svc.rec._user_vector(list(h)) for h in beh["history"]]).astype(np.float32)
    items = svc.rec.item_vecs
    exact = np.argsort(-(queries @ items.T), axis=1)[:, :10]
    hnsw = svc.ann.index.hnsw
    configured = int(hnsw.efSearch)
    sweep = []
    for ef in (32, 64, 128, 256):
        hnsw.efSearch = ef
        t0 = time.perf_counter()
        found = np.concatenate([svc.ann.index.search(q[None, :], 10)[1] for q in queries])
        ms = (time.perf_counter() - t0) * 1000 / len(queries)
        rec = float(np.mean([len(set(f) & set(e)) / 10 for f, e in zip(found, exact, strict=True)]))
        sweep.append({"ef_search": ef, "recall_at_10": round(rec, 4), "search_ms": round(ms, 4)})
        print(f"efSearch={ef:4d}  recall@10 {rec:.3f}  search {ms:.3f} ms/query")
    hnsw.efSearch = configured
    recall = next(r["recall_at_10"] for r in sweep if r["ef_search"] == configured)

    # the alternative: score every item exactly, one query at a time
    t0 = time.perf_counter()
    for q in queries:
        s = items @ q
        np.argpartition(-s, 10)[:10]
    exact_ms = (time.perf_counter() - t0) * 1000 / len(queries)
    print(f"exact numpy scan over {len(items):,} items: {exact_ms:.3f} ms/query")

    machine = {"platform": platform.platform(), "processor": platform.processor(),
               "cpus": os.cpu_count(), "python": platform.python_version(),
               "numpy": np.__version__, "faiss": faiss.__version__}
    out = cfg.paths.artifacts / "latency.json"
    out.write_text(json.dumps({**pct, "mean": round(float(arr.mean()), 3), "top_k": args.top_k,
                               "ef_search": configured, "recall_at_10": round(recall, 4),
                               "ef_sweep": sweep, "exact_scan_ms": round(exact_ms, 4),
                               "n_items": len(items), "machine": machine}, indent=2))
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
