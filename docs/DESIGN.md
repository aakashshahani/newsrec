# Design decisions and tradeoffs

This is the "why" behind NewsRec. The README shows what it does; this explains the choices,
the things that did not work, and what I would change for real production.

## 1. Why news, and why this is not another MovieLens SVD

The usual recommender example is MovieLens plus SVD. That is a solved, static
problem: the same movies exist at train and test time, so a model that memorizes a
user-by-item matrix does fine. It teaches you almost nothing about the hard part of real
recommendation, which is that the catalog and the audience are always changing.

News is the opposite. On MINDsmall, measured directly in `scripts/run_eda.py`:

- **45.5%** of the candidate articles at eval time never appeared in training.
- **88.1%** of the users at eval time never appeared in training.
- Overall click-through rate is **4.0%**, so the signal is rare and imbalanced.

Those three numbers decide the whole architecture. Any model that keys off a learned
user-id or item-id embedding is blind to most of the eval set. That is exactly what the
baselines demonstrate, and exactly what the content models fix.

## 2. Metric choice

MIND is an impression-ranking task: for each impression the user was shown a slate of
candidates and clicked some. So the metrics are computed per impression and averaged:

- **AUC** per impression: can the model separate clicked from non-clicked in this slate.
- **MRR**: how high is the first real click ranked.
- **nDCG@5 / nDCG@10**: graded ranking quality at the top, where users actually look.
- **Coverage**: fraction of the articles shown on the dev day that ever reach a top-10. It
  catches a model that recommends the same 50 articles to everyone, but it is not a
  diversity or quality measure: higher is not better by itself, and a random ranker scores
  about 0.66, more than any model here.

These are the official MIND leaderboard metrics, so the numbers here are comparable to
published work rather than a private yardstick. RMSE, the reflex metric for rating
prediction, is meaningless here because there are no ratings, only clicks and a ranking.

## 3. Model progression

The point is not one model, it is a ladder where each rung isolates one idea.

| Model | What it adds | AUC |
|-------|--------------|-----|
| Popularity | recency/popularity prior, cold-start floor | 0.525 |
| SVD | latent collaborative structure | 0.528 |
| ALS | implicit-feedback confidence weighting | 0.529 |
| Two-tower + content | reads article text, cold-start native | 0.667 |
| SASRec (sequential) | order and recency of the click stream | 0.553 |
| Hybrid | blend of the above | 0.6605 |
| Re-ranker (two-stage) | retrieval score + point-in-time popularity/freshness/context | 0.668 |

The baselines sit within 0.004 AUC of each other. That is the finding, not a disappointment:
with 88% cold users, SVD and ALS have no vector for most people and quietly fall back to
popularity, so they cannot pull away from it. This is the honest motivation for everything
that follows.

## 4. The cold-start fix: a content two-tower

The item tower encodes an article from its content (a sentence-transformer embedding of the
title and abstract, plus a category embedding) rather than from an id. So a brand-new
article still gets a vector. The user tower attention-pools the content vectors of the
articles the person has read. Score is a dot product.

Two consequences fall out of that one decision:

1. **Cold-start is solved by construction.** The 45% of dev articles that were never seen in
   training are scored exactly like any other, because the tower only ever needed their text.
2. **The item vectors are static and precomputable.** That is what makes the FAISS index and
   the roughly one-millisecond serving path possible (section 6).

Training uses in-impression negatives: for each clicked article, sample a few non-clicked
articles from the same slate and train the click to win a softmax. This matches how the data
was generated (a real slate the user chose within) far better than sampling random negatives
from the whole catalog.

The training length was first set to 5 epochs without a validation day (dev AUC 0.6523). A later
study chose it on 14 November and got 11 epochs, with a mean dev AUC of 0.6646 over five seeds
(sd 0.0031, `scripts/seed_study.py`). The shipped model now trains for 11 epochs on the project's
usual seed and scores 0.6674.

Why a sentence-transformer instead of training text encoders end to end? On a laptop, a
frozen MiniLM embedding gives 90% of the quality for 1% of the compute, and it keeps the
training loop fast enough to iterate. Fine-tuning the text encoder is the obvious next
upgrade with a GPU.

## 5. The sequential model: content-SASRec

Standard SASRec learns an id embedding per item and runs a causal transformer over the click
sequence to predict the next item. On MIND that walks straight back into the cold-start trap.
So this variant feeds the transformer the *content* vector of each clicked article and scores
candidates by content too. It keeps SASRec's strength, modeling the order and recency of what
someone reads, without reintroducing id-based blindness. It is a natural fit for news, where
what you want next depends on the arc of the last few things you read, not just your all-time
average taste.

The honest result: content-SASRec (AUC 0.553) clears the classical baselines but lands well
below the two-tower (0.667), and the tuned hybrid (0.6605) does not beat the two-tower either.
Two likely reasons, neither tested by a retraining run yet. First, objective mismatch: SASRec trains on next-item prediction against random catalog negatives,
which is easier and less aligned with the impression-ranking eval than the two-tower's
in-slate negatives. Second, dominance: on cold-start news the content signal is probably so
strong that blending weaker collaborative and sequential scores mostly injects noise. So the model
that actually ships is the two-tower on its own. Building the sequential model and the hybrid
was still worth it, because "we tried it, measured it, and it did not help" is a real result,
and knowing when not to ship added complexity is the more senior instinct.

## 6. Serving architecture and the latency budget

The serving path is deliberately decoupled from training:

- Training produces a **numpy bundle** (item vectors + the user-encoder attention weights) and
  a **FAISS HNSW index** over the item vectors.
- The API and dashboard load only that bundle. They do **not** import torch or
  sentence-transformers, so the serving Docker image has no torch.

A request does three cheap things: pool the history into a query vector (a few small matmuls),
ask FAISS HNSW for the top candidates by inner product, and drop already-seen articles. HNSW
gives approximate nearest neighbors (recall@10 94.8% at ef_search 64), and the whole request
takes about a millisecond at p99, which keeps it in budget. An LRU cache short-circuits repeat histories. This is candidate generation, the same
shape of system a real feed runs, just at laptop scale.

Tradeoff: HNSW is approximate. At this catalog size an exact scan would be fast enough too; at hundreds
of millions of items you tune `efSearch` to trade recall for latency, and you would add a
heavier re-ranker on top of the retrieved candidates. That two-stage retrieve-then-rank split
is the standard production pattern and where this design would grow next.

## 7. A/B simulation and its pitfalls

The A/B module replays logged impressions and scores click@1 under two strategies: the share
of impressions whose top-ranked shown candidate is one the user actually clicked. The control
arm is popularity from training-week counts, which is close to random on the dev day, so the
lift is the same evidence as the offline ranking metrics, not an independent CTR measurement.
Choices that matter:

- **Randomize on the user, not the impression.** A user is hashed to one arm so all their
  impressions get the same strategy. Splitting a single user across arms leaks and inflates
  significance.
- **click@1 via replay.** We only ever re-rank the candidates that were actually shown, so
  the estimate is an honest counterfactual, not a guess about unseen items.
- **Report significance, not just direction.** A two-proportion z-test and a 95% CI on the
  lift. The module also computes the sample size for 80% power, but computed from the
  observed effect it says nothing new, so the CI is the number to read.
- **Analyze at the unit you randomized.** Impressions from one user are correlated, so the
  impression-level z-test understates the variance. The module also reports a user-clustered
  (delta-method) CI and p-value, which is the one to trust when users see many impressions.

What this offline sim cannot capture is worth naming: novelty and
primacy effects (a new model gets a temporary bump just for being different), position bias in
the logged data, network effects, and the fact that offline click@1 is a proxy for the metric the
business actually cares about (long-term retention). Offline A/B narrows the field; it does not
replace an online test.

## 8. The two-stage re-ranker, and the leak I shipped first

Production feeds retrieve candidates and then re-rank them with a heavier, feature-rich model,
so this adds that second stage: a LightGBM LambdaRank model over the two-tower score plus the
signals the content tower cannot express (article popularity, freshness, and category fit).

The first version scored about 0.05 AUC below the two-tower alone. A control (a re-ranker on
the retrieval score only) reproduced the two-tower almost exactly (0.6673 vs 0.6674 with today's model), so the
drop came from the added features. I explained it as non-stationarity: popularity counted on
the training week is stale by the held-out dev day. That story was plausible and wrong.

The real cause was label leakage. Popularity and age were computed once over the whole
training log and attached to every training row, so each row's click count included the very
click it was learning to predict. In training, "popular" partly meant "clicked here", so the
ranker learned to trust it far more than it deserved, and on the dev day it couldn't be that
good. (Popularity and age take about 37% of the leaky model's splits and 39% of the fixed
one's: the fix didn't make the ranker use them less, it made them mean the same thing in
training as at test time.) The fix is point-in-time features: every count uses only impressions strictly
before the one being scored, and an article's age is measured at that impression's time
(`features/point_in_time.py`, with tests that a row never sees its own click).

The same model, retrained (`scripts/reranker_ablation.py`), with 95% intervals on the AUC
difference from the two-tower from a bootstrap that resamples users:

| Features | AUC | minus two-tower |
|----------|-----|-----------------|
| Leaky (original) | 0.6180 | -0.0494 [-0.0515, -0.0472] |
| Point-in-time, counts frozen at the end of training | 0.6678 | +0.0005 [-0.0003, +0.0012] |
| Point-in-time, live counts that include earlier dev-day clicks | 0.6601 | -0.0073 [-0.0083, -0.0063] |
| Retrieval score only (control) | 0.6673 | -0.0001 [-0.0005, +0.0002] |

So the whole regression was the leak. Fixed, the re-ranker ties the two-tower on AUC. It is
slightly higher on MRR (0.318 vs 0.317) and nDCG@10 (0.415 vs 0.413), with no intervals
computed, so I count those as ties too, and it covers more of the catalog (60% vs 58%), which
is not a quality win on its own. Live counters did worse: the ranker learned what counts look like after up to six
days of history, and a few hours into the dev day they look different. A tie doesn't justify
a second model, a feature pipeline and a training job, so the two-tower still ships alone.

Two lessons, both worth more than the model. A control experiment tells you *where* a
regression lives, not *why*; I stopped one step early and wrote a confident explanation.
And any feature computed from the same log as the labels needs a point-in-time cut, or the
offline number is fiction. One known gap remains: the two-tower scores its own training
impressions when the ranker trains, so the ranker sees a retrieval score that is a little
better in training than at test time. Training the ranker on a slice the retriever never saw
would close it.

## 9. What I would do next

- Fine-tune the text encoder end to end on a GPU instead of freezing MiniLM (the largest
  expected gain, deferred because it is impractical on CPU).
- Train the re-ranker on impressions the retriever never trained on, so the retrieval score it
  learns from is as noisy as it will be at serving time.
- Replace the offline click@1 proxy with a proper counterfactual estimator (IPS/doubly robust).
- Move artifacts to a store with versioning and add a model registry, so the API can roll
  models forward and back.
