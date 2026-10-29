<p align="center">
  <img src="assets/banner.svg" alt="NewsRec: news recommendation on the MIND dataset" width="100%">
</p>

# NewsRec

[![CI](https://github.com/aakashshahani/newsrec/actions/workflows/ci.yml/badge.svg)](https://github.com/aakashshahani/newsrec/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Tests](https://img.shields.io/badge/tests-17%20passing-brightgreen.svg)

An end-to-end news recommendation system built on the [MIND](https://msnews.github.io/) dataset (Microsoft News, ~50k users, ~65k articles, 156k impression logs). It runs the full lifecycle: data pipeline, offline evaluation, classical baselines, a content-based two-tower neural retriever, a sequential transformer, a hybrid, an A/B simulation, and a low-latency serving API with a FAISS index and a Streamlit dashboard.

News is a deliberate choice, not a convenience. Articles are born and die within hours, so at evaluation time almost half the candidate articles and almost all of the users were never seen in training. That makes cold-start the central problem rather than an afterthought, and it is the reason a classical user-item matrix approach, the kind that wins on MovieLens, quietly falls apart here.

Two ideas run through the whole project. The first is that cold-start is solved by reading content, not by memorizing ids: the model represents an article by its text so a brand-new article still gets a vector, which is what lets it beat the baselines and serve retrieval from a static index. The second is honest reporting: the sequential model and the hybrid are included with their real numbers even though neither beats the two-tower, because knowing when not to ship added complexity is part of the work.

## Results

Evaluated on all 73,152 MINDsmall dev impressions with MIND's official ranking metrics.

| Model | AUC | MRR | nDCG@5 | nDCG@10 | Coverage | p99 latency |
|-------|-----|-----|--------|---------|----------|-------------|
| Popularity | 0.5254 | 0.2285 | 0.2343 | 0.2991 | 0.374 | |
| SVD (matrix factorization) | 0.5280 | 0.2306 | 0.2371 | 0.3013 | 0.387 | |
| ALS (implicit feedback) | 0.5287 | 0.2311 | 0.2379 | 0.3019 | 0.397 | |
| **Two-tower + content** | **0.6523** | **0.3080** | **0.3358** | **0.4004** | **0.571** | **2.8 ms** |
| SASRec (sequential) | 0.5533 | 0.2416 | 0.2572 | 0.3219 | 0.413 | |
| Hybrid (blend) | 0.6470 | 0.3055 | 0.3323 | 0.3955 | 0.491 | |
| Re-ranker (two-stage) | 0.6049 | 0.2987 | 0.3250 | 0.3808 | 0.422 | |

AUC, MRR, and nDCG are computed per impression and averaged, which is how MIND is scored, so these numbers are comparable to published work rather than a private yardstick. The content two-tower beats the best classical baseline by **+0.124 AUC, about +23% relative**, and nearly doubles catalog coverage, while serving a recommendation end to end in under 3 ms at p99.

<p align="center">
  <img src="assets/model_comparison.png" alt="Two-tower AUC clears the ID-based baselines" width="70%">
</p>

The three baselines sit within 0.004 AUC of each other. That is the finding, not a bug: with 88% cold users they have no learned vector for most people and fall back to popularity, so they can only inch past it.

<p align="center">
  <img src="assets/coldstart.png" alt="45% cold items and 88% cold users in the dev set" width="52%">
</p>

## Try it

The full pipeline needs the MIND data, but training produces a small numpy serving bundle and a FAISS index, so the API runs on those artifacts alone with no torch and no dataset reload:

```bash
uvicorn newsrec.serving.api:app --app-dir src --port 8000

curl -s localhost:8000/recommend -H 'content-type: application/json' \
  -d '{"history": ["N10059", "N23576"], "top_k": 5}'
# { "items": [ { "news_id": "...", "title": "...", "category": "...",
#               "score": ..., "reason": "Because you read: ..." }, ... ],
#   "latency_ms": ..., "cold_start": false }
```

## Dashboard

The Streamlit dashboard picks a real dev user and shows what the retriever recommends next,
with the reason behind each article and the live serving latency.

<p align="center">
  <img src="assets/dashboard.png" alt="NewsRec Streamlit dashboard showing recommendations with explanations" width="90%">
</p>

## Architecture

```mermaid
flowchart TB
    subgraph offline["OFFLINE (train)"]
        direction LR
        RAW["MIND behaviors + news"] --> FEAT["content features<br/>text embeddings + category"]
        RAW --> INTER["user-item matrix"]
        INTER --> BASE["baselines<br/>popularity / SVD / ALS"]
        FEAT --> TT["two-tower retriever<br/>attention user + content item"]
        FEAT --> SAS["SASRec<br/>sequential transformer"]
        TT --> BLEND["hybrid blend"]
    end
    TT -. item vectors .-> IDX["FAISS HNSW index"]
    TT -. user encoder + item vectors .-> BUNDLE["numpy serving bundle"]
    subgraph online["ONLINE (serving)"]
        API["FastAPI /recommend<br/>history pooling + ANN + cache"] --> RESP["ranked articles<br/>+ explanations"]
        DASH["Streamlit dashboard"]
    end
    IDX --> API
    BUNDLE --> API
    BUNDLE --> DASH
```

## Tech stack

Python, PyTorch, sentence-transformers, scikit-learn, implicit (ALS), LightGBM, FAISS, NumPy, pandas, statsmodels, FastAPI, Streamlit, Docker, GitHub Actions, pyarrow, matplotlib.

## Project structure

```
newsrec/
  data/{raw,processed}/       gitignored; MIND download + Parquet cache
  artifacts/                  gitignored; embeddings, model bundle, FAISS index, results
  config.yaml                 one source of truth for paths, models, serving
  src/newsrec/
    data/       download.py, loader.py, eda.py       P0  fetch, parse, cold-start EDA
    eval/       metrics.py, harness.py, results.py   P1  AUC/MRR/nDCG, eval loop, board
    models/     interactions.py, popularity.py,      P1  user-item matrix + baselines
                mf.py                                P1  SVD, ALS with cold-start fallback
                two_tower.py                         P2  content retriever (the winner)
                sasrec.py                            P3  content-based sequential transformer
                hybrid.py                            P4  score blend
                reranker.py                          P6  LightGBM two-stage re-ranker
    features/   text.py                              P2  sentence-transformer embeddings
                ranking.py                           P6  freshness/popularity/context features
    serving/    ann.py, service.py, api.py           P5  FAISS index, service, FastAPI
    experiments/ab_test.py                           P4  A/B simulation with significance
    dashboard/  app.py                               P5  Streamlit demo
  scripts/                    thin CLIs that orchestrate the above
  tests/                      metrics, data invariants, model/experiment, API smoke
  docker/Dockerfile, docker-compose.yml, Makefile
  docs/DESIGN.md, docs/STUDY_GUIDE.md
```

## Pipeline, phase by phase

### P0. Data and the cold-start problem

The loader pulls MINDsmall from the Hugging Face mirror (Microsoft revoked public access to the original Azure blob, which now returns HTTP 409), parses `behaviors.tsv` and `news.tsv` into typed list columns, and caches Parquet so every later step loads in a fraction of a second. The EDA is not decoration: it measures the numbers that decide the architecture.

- **45.5%** of dev candidate articles never appeared in training.
- **88.1%** of dev users never appeared in training.
- Overall click-through rate is **4.0%**, and the average user has **32.5** prior clicks.

The first two numbers are the entire argument for this project. Any model keyed on a user id or item id is blind to most of the eval set, so the strong models have to represent users and items by content, which stays defined for something published one minute ago.

### P1. Baselines and the evaluation harness

MIND is an impression-ranking task: each impression is a slate of candidates with binary click labels, and a model scores each candidate. The harness computes AUC, MRR, and nDCG@k per impression and averages them, plus catalog coverage as a diversity check that ranking metrics miss. Three baselines run through it: popularity (a genuinely strong prior on news), SVD, and ALS on the implicit user-item matrix. SVD and ALS carry a principled fallback, so a cold user or item degrades to popularity rather than crashing, and the scores are combined on a common per-impression z-scored scale. They land within 0.004 AUC of popularity, which quantifies the cold-start ceiling instead of hiding it.

### P2. Content features and the two-tower retriever

Every article is embedded once with a sentence-transformer (title + abstract) over the union of train and dev news, so cold articles get vectors too. The item tower turns that embedding plus a category embedding into a d-dimensional item vector; the user tower attention-pools the item vectors of the articles a person has read; the score is a dot product. Training uses in-impression negatives: for each clicked article, sample a few non-clicked articles from the same slate and train the click to win a softmax, which matches how the data was generated. Two things fall out of the content design. Cold-start is solved by construction, and item vectors are static, so they precompute into a numpy bundle and a FAISS index for serving. The result is AUC 0.652, a wide margin over the baselines.

### P3. The sequential model (content-based SASRec)

A causal transformer runs over the content vectors of a user's click sequence and predicts the next article. Feeding it content rather than item-id embeddings keeps it cold-start robust, unlike textbook SASRec. It reaches AUC 0.553, above every classical baseline but below the two-tower. The honest reason is objective mismatch: it trains on next-item prediction against random negatives, which is easier and less aligned with the impression-ranking eval than the two-tower's in-slate negatives. Sequence order helps, but not enough to overcome that here.

### P4. Hybrid and A/B simulation

The hybrid z-scores each component per impression and takes a weighted sum, with weights searched on a small dev slice. It reaches AUC 0.647, which does not beat the two-tower alone: on cold-start news the content signal is so dominant that blending in weaker collaborative and sequential scores adds noise, not lift. So the shipped model is the two-tower on its own. The A/B module then asks whether the offline win shows up as click-through. It randomizes users into arms, replays click@1 on the logged slates, and reports significance properly.

<p align="center">
  <img src="assets/ab_ctr.png" alt="A/B replay: two-tower lifts click-through 80% over popularity" width="52%">
</p>

Two-tower lifts simulated CTR from **10.5% to 18.8%, a +80% relative lift** (absolute +8.4 points, 95% CI [+7.9, +8.9], z = 32.1, p ≈ 1e-225). Only **274 impressions per arm** would be needed to detect this at 80% power (treating impressions as independent; the module also reports a user-clustered CI and p-value, since users are the randomization unit). The offline ranking win translates into a large, unambiguous CTR win.

### P5. Serving

The serving path is deliberately decoupled from training. It loads only the numpy bundle (item vectors plus the user-encoder weights) and the FAISS HNSW index, and imports neither torch nor sentence-transformers, so the Docker image stays small. A request pools the history into a query vector, retrieves candidates from the index by inner product, drops already-seen articles, and attaches a plain-language reason ("Because you read ..."). An LRU cache short-circuits repeat histories, and every request records latency for live p50/p95/p99. A cold-start request with no history falls back to broadly typical articles rather than failing.

### P6. Two-stage re-ranking, and a controlled negative result

Production feeds retrieve candidates and then re-rank them with a heavier, feature-rich model. This builds that second stage: a LightGBM LambdaRank model over the two-tower retrieval score plus the signals the content tower cannot express, article freshness, popularity, and category fit. On MIND it lands at AUC 0.605, below the two-tower alone, and the reason is worth more than the number.

A control settles it. A re-ranker trained on the retrieval score *only* reproduces the two-tower almost exactly (AUC 0.6521 vs 0.6523), so the pipeline is sound; the drop comes entirely from adding the popularity and freshness features. Two things explain it. News popularity is non-stationary, so popularity counted on the training window is stale by the later dev window, and 45% of dev articles are cold and have no popularity or age at all. The ranker leans on those features (about 37% of its importance) and regresses exactly where cold-start bites, while the two-tower's content signal is time-invariant and holds up across the gap.

The takeaway is not that re-ranking is wrong, it is the standard architecture and would help on a warmer, more stationary catalog. The takeaway is that on fast-churning news, a stale popularity feature is a liability, and a control experiment is how you prove where a regression comes from instead of guessing. So the two-tower still ships alone, and the re-ranker stays as an architecture and an ablation.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/download_data.py      # P0  fetch MINDsmall, parse to Parquet
python scripts/run_eda.py            # P0  cold-start EDA report
python scripts/build_features.py     # P2  sentence-transformer embeddings (one-time)
python scripts/train_baselines.py    # P1  popularity / SVD / ALS + eval
python scripts/train_two_tower.py    # P2  train two-tower, build FAISS index, eval
python scripts/train_sasrec.py       # P3  train sequential model, eval
python scripts/eval_hybrid.py        # P4  blend + full-dev eval
python scripts/train_reranker.py     # P6  two-stage LightGBM re-ranker + eval
python scripts/run_ab_test.py        # P4  A/B simulation
python scripts/benchmark_latency.py  # P5  serving latency
python scripts/make_figures.py       # regenerate README figures
pytest -q                            # all tests
```

Or use the `Makefile` targets (`make data`, `make two-tower`, `make eval-all`, `make api`, `make dashboard`, `make docker-up`).

### Serving API and dashboard

```bash
uvicorn newsrec.serving.api:app --app-dir src --port 8000   # API on :8000
streamlit run src/newsrec/dashboard/app.py                  # dashboard on :8501
docker compose up --build                                    # both in containers
```

`/recommend` returns ranked articles with reasons, `/health` reports what is loaded, and `/metrics` exposes live latency percentiles and cache stats.

## Serving latency

Measured one request at a time (the number that matters for a feed budget) over 3,000 distinct users with the cache off: **p50 0.63 ms, p95 1.7 ms, p99 2.8 ms**. This is candidate generation done the production way, pooling a query vector and retrieving from an approximate-nearest-neighbor index, rather than scoring the whole catalog per request. HNSW is approximate, but at this catalog size it is effectively exact; the knob to trade recall for latency (`efSearch`) is exposed in `config.yaml`. Because item vectors are precomputed, the serving process never touches a neural network at request time, which is why the latency is a couple of milliseconds instead of tens.

## Scaling and next steps

The two-tower plus ANN design is the retrieval half of how production feeds actually work. At hundreds of millions of items you keep the same shape and add a second stage: retrieve a few hundred candidates from the index, then re-rank them with a heavier model that can afford richer features. The FastAPI app is stateless and scales horizontally; the FAISS index and item vectors are the shared read-only tier and would move to a sharded ANN service (or a managed vector database) with periodic rebuilds as the catalog turns over.

Planned next, in return order: fine-tune the text encoder end to end on a GPU instead of freezing it, add recency and impression-frequency features (news decays in hours), add a gradient-boosted re-ranker on top of retrieval, and replace the offline click@1 proxy with a proper counterfactual estimator (inverse propensity scoring) before trusting any offline A/B number as a production decision.

## Beyond news

The hard part here is not news, it is the cold-start, content-heavy, fast-churning shape of the problem, and that shape is everywhere feeds and catalogs change quickly. Short-video and reels ranking, marketplace and listings search, music and podcast discovery, and any store adding new products daily all face the same core issue: the id-based collaborative model that works in a textbook cannot score the item that appeared a minute ago. The machinery transfers directly: content towers for cold-start, ANN retrieval for latency, sequential models for order, and an A/B protocol that reports significance rather than a vibe.

## Documentation

[`docs/DESIGN.md`](docs/DESIGN.md) covers the design decisions and tradeoffs behind each phase, written as interview material.

## License

[MIT](LICENSE)
