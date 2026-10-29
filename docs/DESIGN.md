# Design decisions and tradeoffs

This is the "why" behind NewsRec. The README shows what it does; this explains the choices,
the things that did not work, and what I would change for real production. It is written to
be the spine of an interview conversation.

## 1. Why news, and why this is not another MovieLens SVD

Most recommender portfolio projects are MovieLens plus SVD. That is a solved, static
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
- **Coverage**: fraction of the catalog that ever reaches a top-10, a diversity check that
  ranking metrics miss. A model can score well while recommending the same 50 articles to
  everyone, and coverage is how you catch that.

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
| Two-tower + content | reads article text, cold-start native | 0.652 |
| SASRec (sequential) | order and recency of the click stream | 0.553 |
| Hybrid | blend of the above | 0.647 |
| Re-ranker (two-stage) | retrieval score + freshness/popularity/context | 0.605 |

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
   the sub-millisecond serving path possible (section 6).

Training uses in-impression negatives: for each clicked article, sample a few non-clicked
articles from the same slate and train the click to win a softmax. This matches how the data
was generated (a real slate the user chose within) far better than sampling random negatives
from the whole catalog.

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
below the two-tower (0.652), and the tuned hybrid (0.647) does not beat the two-tower either.
Two reasons, both worth saying out loud in an interview rather than papering over. First,
objective mismatch: SASRec trains on next-item prediction against random catalog negatives,
which is easier and less aligned with the impression-ranking eval than the two-tower's
in-slate negatives. Second, dominance: on cold-start news the content signal is so strong
that blending weaker collaborative and sequential scores mostly injects noise. So the model
that actually ships is the two-tower on its own. Building the sequential model and the hybrid
was still worth it, because "we tried it, measured it, and it did not help" is a real result,
and knowing when not to ship added complexity is the more senior instinct.

## 6. Serving architecture and the latency budget

The serving path is deliberately decoupled from training:

- Training produces a **numpy bundle** (item vectors + the user-encoder attention weights) and
  a **FAISS HNSW index** over the item vectors.
- The API and dashboard load only that bundle. They do **not** import torch or
  sentence-transformers. The serving Docker image is correspondingly small.

A request does three cheap things: pool the history into a query vector (a few small matmuls),
ask FAISS HNSW for the top candidates by inner product, and drop already-seen articles. HNSW
gives near-exact nearest neighbors in well under a millisecond, which is what keeps p99 in
budget. An LRU cache short-circuits repeat histories. This is candidate generation, the same
shape of system a real feed runs, just at laptop scale.

Tradeoff: HNSW is approximate. At this catalog size it is effectively exact, but at hundreds
of millions of items you tune `efSearch` to trade recall for latency, and you would add a
heavier re-ranker on top of the retrieved candidates. That two-stage retrieve-then-rank split
is the standard production pattern and where this design would grow next.

## 7. A/B simulation and its pitfalls

The A/B module replays logged impressions to estimate click-through under two strategies.
Choices that matter:

- **Randomize on the user, not the impression.** A user is hashed to one arm so all their
  impressions get the same strategy. Splitting a single user across arms leaks and inflates
  significance.
- **click@1 via replay.** We only ever re-rank the candidates that were actually shown, so
  the estimate is an honest counterfactual, not a guess about unseen items.
- **Report significance, not just direction.** A two-proportion z-test, a 95% CI on the lift,
  and the sample size needed for 80% power. The power number is the difference between "we saw
  a bump" and "we can act on the bump."
- **Analyze at the unit you randomized.** Impressions from one user are correlated, so the
  impression-level z-test understates the variance. The module also reports a user-clustered
  (delta-method) CI and p-value, which is the one to trust when users see many impressions.

What this offline sim cannot capture, and what I would call out in the interview: novelty and
primacy effects (a new model gets a temporary bump just for being different), position bias in
the logged data, network effects, and the fact that offline CTR is a proxy for the metric the
business actually cares about (long-term retention). Offline A/B narrows the field; it does not
replace an online test.

## 8. The two-stage re-ranker, and a control experiment

Production feeds retrieve candidates and then re-rank them with a heavier, feature-rich model,
so this adds that second stage: a LightGBM LambdaRank model over the two-tower score plus the
signals the content tower cannot express (article freshness, popularity, and category fit). It
reaches AUC 0.605, below the two-tower alone, and the interesting part is how I know why.

I ran a control. A re-ranker trained on the retrieval score *only* reproduces the two-tower
almost exactly (AUC 0.6521 vs 0.6523), because a single monotonic feature preserves the
ordering. So the pipeline is sound and the regression comes entirely from adding the extra
features, not from a bug. Two effects explain it. First, non-stationarity: news popularity
counted on the training window is stale by the later dev window, so it is a misleading feature.
Second, cold-start: 45% of dev articles have no popularity or age at all, and the ranker leans
on those features (about 37% of its importance), so it degrades exactly where cold-start bites.
The two-tower's content signal is time-invariant, which is why it survives the temporal gap.

The lesson is not that re-ranking is wrong; it is the standard architecture and would be
expected to help on a warmer, more stationary catalog. The lesson is that a control experiment
is how you attribute a regression to a cause instead of guessing, and that a stale popularity
feature is a genuine liability on fast-churning content. The two-tower ships alone; the
re-ranker stays as the architecture and the ablation.

## 9. What I would do next

- Fine-tune the text encoder end to end on a GPU instead of freezing MiniLM (the largest
  expected gain, deferred because it is impractical on CPU).
- Replace stale total popularity with a causal recent-popularity feature (clicks in the last
  few hours), which is the honest fix for the re-ranker's non-stationarity problem.
- Replace the offline CTR proxy with a proper counterfactual estimator (IPS/doubly robust).
- Move artifacts to a store with versioning and add a model registry, so the API can roll
  models forward and back.
