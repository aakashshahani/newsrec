"""Measure real serving latency: many distinct users, cache off, report p50/p95/p99.

Cache hits would flatter the numbers, so every request here uses a different dev user with
caching disabled. This is the latency figure that goes in the README.
"""
import argparse

import _bootstrap  # noqa: F401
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

    out = cfg.paths.artifacts / "latency.json"
    out.write_text(__import__("json").dumps({**pct, "mean": round(float(arr.mean()), 3),
                                             "top_k": args.top_k}, indent=2))
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
