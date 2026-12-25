<p align="center">
  <img src="assets/banner.svg" alt="NewsRec: news recommendation on the MIND dataset" width="100%">
</p>

# NewsRec

[![CI](https://github.com/aakashshahani/newsrec/actions/workflows/ci.yml/badge.svg)](https://github.com/aakashshahani/newsrec/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**[Try it: newsrec.vercel.app](https://newsrec.vercel.app)**. Click a few headlines and the trained model ranks a real day of Microsoft News for you, in your browser. Its rankings are checked against the Python model's in CI, on random, long and empty reading histories.

An end-to-end news recommendation system built on the [MIND](https://msnews.github.io/) dataset (Microsoft News, MINDsmall: about 50k users per split, 65k articles, 157k training and 73k dev impressions). It runs the full lifecycle: data pipeline, offline evaluation, classical baselines, a content-based two-tower neural retriever, a sequential transformer, a hybrid, an A/B simulation, and a low-latency serving API with a FAISS index and a Streamlit dashboard.

News is a deliberate choice, not a convenience. Articles are born and die within hours, so at evaluation time almost half the candidate articles and almost all of the users were never seen in training. That makes cold-start the central problem rather than an afterthought, and it is the reason a classical user-item matrix approach, the kind that wins on MovieLens, quietly falls apart here.

## In plain English

A news site has to decide which handful of articles to show each reader. The usual approach learns from who clicked what, but news has a twist: most of the articles worth showing today didn't exist last week, so there's no click history to learn from. NewsRec's main model reads instead. It turns each article's headline and summary into a vector of numbers that captures what it's about, turns each reader into a weighted average of what they've read, and recommends the articles that sit closest. A brand-new article still has words, so it still gets a fair chance. Everything is measured on Microsoft's public MIND dataset, with the same scoring the research papers use.

Two ideas run through the whole project. The first is that cold-start is solved by reading content, not by memorizing ids: the model represents an article by its text so a brand-new article still gets a vector, which is what lets it beat the baselines and serve retrieval from a static index. The second: the sequential model and the hybrid are included with their real numbers even though neither beats the two-tower, because knowing when not to ship added complexity is part of the work.

## Results

Evaluated on all 73,152 MINDsmall dev impressions with MIND's official ranking metrics (the hybrid on 90% of them, see the note). MIND's test labels are hidden, so the dev set is the held-out set here.

| Model | AUC | MRR | nDCG@5 | nDCG@10 | Coverage | p99 latency |
|-------|-----|-----|--------|---------|----------|-------------|
| Popularity | 0.5254 | 0.2285 | 0.2343 | 0.2991 | 0.374 | |
| SVD (matrix factorization) | 0.5280 | 0.2306 | 0.2371 | 0.3013 | 0.387 | |
| ALS (implicit feedback) | 0.5287 | 0.2311 | 0.2379 | 0.3019 | 0.397 | |
| **Two-tower + content** | **0.6674** | **0.3165** | **0.3489** | **0.4129** | **0.577** | **1.09 ms** |
| SASRec (sequential) | 0.5533 | 0.2416 | 0.2572 | 0.3219 | 0.413 | |
| Hybrid (blend)* (90% hold-out, 65,744 impr.) | 0.6605 | 0.3136 | 0.3440 | 0.4067 | 0.486* | |
| Re-ranker (two-stage) | 0.6678 | 0.3179 | 0.3512 | 0.4148 | 0.605 | |

\* The hybrid's blend weights are tuned on 10% of dev users, so it's scored on the other 90% (65,744 impressions), where the two-tower gets 0.6674. Its coverage is over that subset too, so it isn't comparable to the other rows. The re-ranker ties the two-tower: +0.0005 AUC, 95% interval −0.0003 to +0.0012 when resampling users. With the label leak its first version had, it scores 0.6180, see P6.

Coverage is the share of the articles shown on the dev day that reach at least one top-10. It is not a diversity or quality measure, and higher is not better by itself: a random ranker scores about 0.66 (measured on dev), more than any model here. AUC skips slates where every candidate was clicked, since AUC is undefined there; MRR and nDCG use every impression.

### How much of 0.667 is luck, and was the training length right?

The first version of this model trained for 5 epochs, a length I had never checked on a separate day. `scripts/seed_study.py` does that, with the steps fixed before the first dev score:

1. Train on the first five days of the training week and score the sixth (14 November) after every epoch, for three seeds. The best mean AUC came at **11 epochs**.
2. Retrain on the whole week for 11 epochs with five other seeds, and score each model on the dev day once.

| | Dev AUC | nDCG@10 |
|---|---|---|
| First version: 5 epochs, seed 42 | 0.6523 | 0.4004 |
| 11 epochs, mean of five seeds | 0.6646 (sd 0.0031, range 0.6599 to 0.6679) | 0.4123 (sd 0.0022) |
| **Leaderboard and live site: 11 epochs, seed 42** | **0.6674** | **0.4129** |

All five longer runs beat the first version, so I retrained the shipped model for 11 epochs and reran every comparison below against it. Its seed, 42, is the one the project always used, fixed before the run. It landed about one standard deviation above the five-seed mean, so read **0.665** as what this recipe usually gives and 0.667 as what this run gave. The spread also says how to read small gaps: two runs that differ only in their seed are typically 0.003 to 0.004 AUC apart, more than the re-ranker's +0.0005. The dev day picked neither the length nor the seeds, but earlier design choices were made looking at it, so these numbers are still a little optimistic. Every score is in `docs/seed_study.json`.

AUC, MRR, and nDCG are computed per impression and averaged, which is how MIND is scored, so these numbers are comparable to published work rather than a private yardstick. The content two-tower beats the best classical baseline by **+0.139 AUC, about +26% relative**, and raises catalog coverage from 40% to 58% (ALS 0.397, two-tower 0.577), while serving a recommendation in about 1.1 ms at p99.

<p align="center">
  <img src="assets/model_comparison.png" alt="Two-tower AUC clears the ID-based baselines" width="70%">
</p>

The three baselines sit within 0.004 AUC of each other. That is the finding, not a bug: with 88% cold users they have no learned vector for most people and fall back to popularity, so they can only inch past it.

<p align="center">
  <img src="assets/coldstart.png" alt="45% cold items and 88% cold users in the dev set" width="52%">
</p>

## Try it

The quickest way is the [site](https://newsrec.vercel.app): it ships the two-tower's item vectors for 642 of the 5,369 articles shown on the dev day (MIND's held-out validation day; its terms do not allow passing the dataset on, so the site carries a sample) and its user encoder, and runs the same math as the service in JavaScript. It also carries the results below, drawn from the saved artifacts.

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
    config.py                                        config.yaml loader
    eval/       metrics.py, harness.py, results.py   P1  AUC/MRR/nDCG, eval loop, board
                grouped.py                           P6  flat-layout scoring, user-clustered CIs
    models/     base.py                              P1  the Recommender interface
                interactions.py, popularity.py,      P1  user-item matrix + baselines
                mf.py                                P1  SVD, ALS with cold-start fallback
                two_tower.py                         P2  content retriever (the winner)
                two_tower_scorer.py                  P2  torch-free scorer the API loads
                sasrec.py                            P3  content-based sequential transformer
                hybrid.py                            P4  score blend
                reranker.py                          P6  LightGBM two-stage re-ranker
    features/   text.py                              P2  sentence-transformer embeddings
                point_in_time.py                     P6  leak-free popularity/age/context features
    serving/    ann.py, service.py, api.py           P5  FAISS index, service, FastAPI
    experiments/ab_test.py                           P4  A/B simulation with significance
    dashboard/  app.py                               P5  Streamlit demo
  scripts/                    thin CLIs that orchestrate the above
  tests/                      metrics, data, models, A/B, leakage, service, API on real FAISS
  site/                       the static demo (scripts/export_site_data.py builds its data)
  docker/Dockerfile, docker-compose.yml, Makefile
  docs/DESIGN.md
```

## Pipeline, phase by phase

### P0. Data and the cold-start problem

The loader pulls MINDsmall from the Hugging Face mirror (Microsoft revoked public access to the original Azure blob, which now returns HTTP 409), parses `behaviors.tsv` and `news.tsv` into typed list columns, and caches Parquet so every later step loads in a fraction of a second. The EDA is not decoration: it measures the numbers that decide the architecture.

- **45.5%** of dev candidate articles never appeared in training.
- **88.1%** of dev users never appeared in training.
- Overall click-through rate is **4.0%**, and the average user has **32.5** prior clicks.

The first two numbers are the entire argument for this project. Any model keyed on a user id or item id is blind to most of the eval set, so the strong models have to represent users and items by content, which stays defined for something published one minute ago.

### P1. Baselines and the evaluation harness

MIND is an impression-ranking task: each impression is a slate of candidates with binary click labels, and a model scores each candidate. The harness computes AUC, MRR, and nDCG@k per impression and averages them, plus catalog coverage (the share of shown articles that ever reach a top-10; it says how spread out the picks are, not whether they are good). Three baselines run through it: popularity (usually a strong prior on news, but here the counts come from the training week, so they are stale on the dev day), SVD, and ALS on the implicit user-item matrix. SVD and ALS carry a principled fallback, so a cold user or item degrades to popularity rather than crashing, and the scores are combined on a common per-impression z-scored scale. They land within 0.004 AUC of popularity, which quantifies the cold-start ceiling instead of hiding it.

### P2. Content features and the two-tower retriever

Every article is embedded once with a sentence-transformer (title + abstract) over the union of train and dev news, so cold articles get vectors too. The item tower turns that embedding plus a category embedding into a d-dimensional item vector; the user tower attention-pools the item vectors of the articles a person has read; the score is a dot product. Training uses in-impression negatives: for each clicked article, sample a few non-clicked articles from the same slate and train the click to win a softmax, which matches how the data was generated. Two things fall out of the content design. Cold-start is solved by construction, and item vectors are static, so they precompute into a numpy bundle and a FAISS index for serving. The result is AUC 0.667, a wide margin over the baselines.

### P3. The sequential model (content-based SASRec)

A causal transformer runs over the content vectors of a user's click sequence and predicts the next article. Feeding it content rather than item-id embeddings keeps it cold-start robust, unlike textbook SASRec. It reaches AUC 0.553, above every classical baseline but below the two-tower. The likely reason is objective mismatch, though I haven't tested it by retraining with in-slate negatives: it trains on next-item prediction against random negatives, which is easier and less aligned with the impression-ranking eval than the two-tower's in-slate negatives. Sequence order helps, but not enough to overcome that here.

### P4. Hybrid and A/B simulation

The hybrid z-scores each component per impression and takes a weighted sum. MIND hides its test labels, so the weights have to be tuned on dev; so the weights are never scored on the users they were tuned on, dev users are split by a hash of their id, the weights are chosen on 10% of them, and the hybrid is scored on the other 90%. It reaches AUC 0.6605 there, against 0.6674 for the two-tower on the same impressions, so it does not beat the two-tower alone, likely because on cold-start news the content signal is so dominant that blending in weaker collaborative and sequential scores adds noise, not lift. So the shipped model is the two-tower on its own. The A/B module then replays the logged slates. It splits users into two halves by a hash of their id, re-ranks each impression's shown candidates with that half's model, and scores click@1: whether the top-ranked candidate is one the user actually clicked.

<p align="center">
  <img src="assets/ab_ctr.png" alt="Offline replay: the two-tower's top pick is a logged click in 19.2% of impressions, popularity's in 10.5%" width="52%">
</p>

In an offline replay of logged slates, the two-tower's top-1 pick is a logged click in **19.2%** of impressions versus **10.5%** for the popularity ranker (+8.7 points, 95% CI +8.2 to +9.2). The two halves are different users (25,064 vs 24,936), not the same impressions scored twice. Users are the randomization unit, so the interval comes from a user-level (delta method) variance; it is barely wider than the impression-level one because the average dev user has about 1.5 impressions. The control is weak: popularity here uses stale training-week counts and is close to random on this data. And these are the same logged clicks the offline metrics use, so this is the same evidence as the ranking table, not an independent CTR measurement. A replay also can't capture how a new ranking would change what people see next.

### P5. Serving

The serving path is deliberately decoupled from training. It loads only the numpy bundle (item vectors plus the user-encoder weights) and the FAISS HNSW index, and imports neither torch nor sentence-transformers, so the Docker image has no torch in it. A request pools the history into a query vector, retrieves candidates from the index by inner product, drops already-seen articles, and attaches a plain-language reason ("Because you read ..."). An LRU cache short-circuits repeat histories, and every request records latency for live p50/p95/p99. A cold-start request with no history falls back to broadly typical articles rather than failing.

### P6. Two-stage re-ranking, and the leak I found in it

Production feeds retrieve candidates and then re-rank them with a heavier, feature-rich model. This builds that second stage: a LightGBM LambdaRank model over the two-tower retrieval score plus what the content tower can't express, how popular and how fresh an article is and how well its category fits the reader.

The first version scored about 0.05 AUC below the two-tower alone. A control (a re-ranker on the retrieval score only) reproduced the two-tower, so the drop came from the extra features, and I explained it as stale popularity: counts from the training week mislead on the dev day. That was wrong. Popularity and age were computed once over the whole training log, so every training row's click count included the very click it was learning to predict. In training, "popular" partly meant "clicked here."

The fix is point-in-time features: every count uses only impressions strictly before the one being scored, and age is measured at that impression's time, with tests that a row never sees its own click. Retraining the same model with nothing else changed (`scripts/reranker_ablation.py`):

| Features | AUC | minus two-tower, 95% CI over users |
|----------|-----|------------------------------------|
| Leaky (original) | 0.6180 | −0.0494 [−0.0515, −0.0472] |
| Point-in-time, counts frozen at the end of training | **0.6678** | +0.0005 [−0.0003, +0.0012] |
| Point-in-time, live counts including earlier dev-day clicks | 0.6601 | −0.0073 [−0.0083, −0.0063] |
| Retrieval score only (control) | 0.6673 | −0.0001 [−0.0005, +0.0002] |

The whole regression was the leak. Fixed, the re-ranker ties the two-tower on AUC. It is slightly higher on MRR and nDCG, but I didn't compute intervals for those, so I treat that as a tie too; it also reaches more of the catalog (60% vs 58%), which isn't a quality win on its own. Two caveats on the 0.6678 row: it is the better of the two point-in-time variants on dev, so it is mildly optimistic, and training rows see counts that start near zero on day one while dev rows see full-week totals. A tie doesn't pay for a second model, a feature pipeline and another training job, so the two-tower still ships alone. Lesson: a control shows *where* a regression is, not *why*, and I stopped one step early.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt     # or requirements-lock.txt for pinned training versions

python scripts/download_data.py      # P0  fetch MINDsmall, parse to Parquet
python scripts/run_eda.py            # P0  cold-start EDA report
python scripts/build_features.py     # P2  sentence-transformer embeddings (one-time)
python scripts/train_baselines.py    # P1  popularity / SVD / ALS + eval
python scripts/train_two_tower.py    # P2  train two-tower, build FAISS index, eval
python scripts/train_sasrec.py       # P3  train sequential model, eval
python scripts/seed_study.py --device cuda  # training length and seed spread, about 75 min on a laptop GPU
python scripts/eval_hybrid.py        # P4  blend + full-dev eval
python scripts/train_reranker.py     # P6  two-stage LightGBM re-ranker + eval
python scripts/reranker_ablation.py  # P6  leaky vs point-in-time features, with CIs
python scripts/run_ab_test.py        # P4  A/B simulation
python scripts/benchmark_latency.py  # P5  serving latency
python scripts/make_figures.py       # regenerate README figures
python scripts/export_site_data.py   # data for the static site in site/
pytest -q                            # all tests
```

Or use the `Makefile` targets (`make data`, `make two-tower`, `make eval-all`, `make api`, `make dashboard`, `make docker-up`).

### Serving API and dashboard

```bash
uvicorn newsrec.serving.api:app --app-dir src --port 8000   # API on :8000
streamlit run src/newsrec/dashboard/app.py                  # dashboard on :8501
docker compose up --build                                    # both in containers
```

`/recommend` returns ranked articles with reasons, `/health` reports what is loaded, and `/metrics` exposes live latency percentiles and cache stats. The API has no auth or rate limiting; it's a demo, not a public service.

## Serving latency

Measured inside the service, one request at a time (the number that matters for a feed budget), over 3,000 distinct users with the cache off: **p50 0.36 ms, p95 0.57 ms, p99 1.09 ms** (on my laptop, a Ryzen with 16 threads; the slowest of three runs, the others gave 0.80 and 1.08 ms at p99). HTTP and JSON add their own overhead on top. This is candidate generation done the production way, pooling a query vector and retrieving from an approximate-nearest-neighbor index, rather than scoring the whole catalog per request. HNSW is approximate: at the configured `ef_search` of 64 its recall@10 is 94.8%, meaning it returns 94.8% of the exact top 10 for the same users. The 5-epoch model's index reached 97.3% with the same settings, so the better model is also harder to index; I haven't found out why. That knob is set in `config.yaml` and applied when the index loads. The benchmark also sweeps it and times an exact scan, one query at a time:

| Search | recall@10 | time per query |
|--------|-----------|----------------|
| HNSW, ef_search 32 | 92.2% | 0.03 ms |
| HNSW, ef_search 64 (configured) | 94.8% | 0.04 ms |
| HNSW, ef_search 128 | 96.2% | 0.08 ms |
| HNSW, ef_search 256 | 96.8% | 0.18 ms |
| Exact numpy scan of all 65,238 vectors | 100% | 0.43 ms |

`python scripts/benchmark_latency.py` reproduces these in under a minute and writes them, with the machine they ran on, to `artifacts/latency.json`. At this size the exact scan is fast enough too; the index is there because the same design has to hold at millions of items. Because item vectors are precomputed, the serving process never touches a neural network at request time, which is why the latency is about a millisecond instead of tens.

## Scaling and next steps

The two-tower plus ANN design is the retrieval half of how production feeds actually work. At hundreds of millions of items you keep the same shape and add a second stage: retrieve a few hundred candidates from the index, then re-rank them with a heavier model that can afford richer features. The FastAPI app is stateless and scales horizontally; the FAISS index and item vectors are the shared read-only tier and would move to a sharded ANN service (or a managed vector database) with periodic rebuilds as the catalog turns over.

Planned next, in return order: fine-tune the text encoder end to end on a GPU instead of freezing it; train the re-ranker on impressions the retriever never trained on (today it learns from retrieval scores that are a little too good, because the two-tower trained on those same impressions); and replace the offline click@1 proxy with a proper counterfactual estimator (inverse propensity scoring) before trusting any offline A/B number as a production decision.

## Testing and CI

`pytest -q` runs 70 tests with no dataset (2 need torch and skip in CI): the metric definitions (AUC checked against scikit-learn), impression parsing, the download hash check, the baselines' cold-start fallback, the hybrid's z-scoring, the A/B arm assignment and clustered variance, the point-in-time features (a row never sees its own click; frozen and live counts see exactly what they should), the service's cache and seen-article filtering, the API end to end on a real FAISS index built over random vectors, the site's JavaScript model against the Python scorer on the exported weights (needs node), that a seed repeats exactly and watching each epoch changes nothing, that the saved seed study followed its protocol, and a check that the README and site don't repeat claims I had to correct.

CI runs ruff, the tests and `pip-audit` against pinned requirements, then builds the serving image and checks it starts without torch. The image runs as an unprivileged user, and model files load with `allow_pickle=False`.

## Things that went wrong

- **The first shipped model was under-trained.** I had set 5 epochs without a validation day. Choosing the length on one gives 11, worth about +0.012 AUC on the dev day on average. The model is retrained and every comparison rerun.
- **My re-ranker leaked the label, and I explained the result wrongly first.** See P6. The ablation and the tests that guard it are the fix.
- **The hybrid was tuned on the data it was scored on.** Its weights came from the first 4,000 dev impressions, which were then part of its score. It still lost to the two-tower, so the conclusion held, but the number was optimistic; it's now tuned and scored on disjoint users.
- **Model files needed pickle to load.** Article ids were saved as object arrays, which made every load `allow_pickle=True`, and that will execute code from a tampered file. They're plain string arrays now.
- **Microsoft revoked the dataset's original download.** The Azure blob returns HTTP 409, so the data comes from a community mirror. The zips are now checked against pinned SHA-256 hashes, so a changed file fails instead of silently moving every number.
- **The README promised things the code didn't do.** `efSearch` was hardcoded rather than set in config, the latency benchmark said "distinct users" but sampled impressions (users could repeat), the cold-start reason said "Popular right now" for what is really "closest to the average article", and a tests badge was stuck at 17. All fixed.
- **CI never tested the API.** The API tests skipped without trained artifacts, which CI never has. They now build a tiny real model on the fly.

## Beyond news

The same problem appears wherever items are new and change quickly: short-video ranking, marketplace listings, music and podcast discovery, and stores that add products daily. An id-based collaborative model cannot score an item that appeared a minute ago. The same parts apply: content towers for cold start, approximate nearest-neighbour retrieval for latency, sequential models for order, and an A/B protocol that reports significance.

## Documentation

[`docs/DESIGN.md`](docs/DESIGN.md) covers the design decisions and tradeoffs behind each phase.

## License

[MIT](LICENSE)

Data: MIND (Microsoft Research License), not covered by this repo's MIT license.
