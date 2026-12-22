# newsrec: notes for AI coding agents

An end-to-end news recommender on MIND: baselines, a content two-tower with FAISS serving, a sequential transformer, a two-stage re-ranker and an A/B simulation (`src/newsrec/`, `scripts/`, `site/`). Read `README.md` before changing any number in it.

## Rules the code and tests enforce (do not weaken them)

- **No feature may see the future.** Re-ranker features are point-in-time: every count uses only impressions strictly before the one being scored, and a row never sees its own click (`tests/test_point_in_time.py`). This is the bug that once cost 0.05 AUC; any new feature needs the same test.
- **Metrics are MIND's official definitions,** checked against scikit-learn (`tests/test_metrics.py`). Do not swap in a custom AUC or nDCG.
- **Tuned on one slice, scored on another.** The hybrid's blend weights are tuned on 10% of dev users and scored on the other 90%; keep tuning and scoring sets disjoint for anything new.
- **A difference is a difference only with an interval.** Report model comparisons with a 95% CI over users; without one, call it a tie.
- **The write-up may not overclaim.** `tests/test_readme_claims.py` bans phrasings that were once wrong (coverage "nearly doubling", coverage as diversity, the A/B replay as a CTR win, dev called test). Change a number only from a result file.
- **The browser demo ranks like the Python model.** `tests/test_site_parity.py` compares `site/model.js` with the API's scorer within 1e-4 at every rank; re-export the site weights after retraining.
- **The serving image never imports torch** and model files load with `allow_pickle=False` (CI checks the image).

## Commands

```bash
pytest -q                          # 66 tests, no dataset needed
ruff check src scripts tests
docker build -f docker/Dockerfile -t newsrec-api .
```

Training and evaluation scripts need the MINDsmall download (see README "Running it") and take a long time on a laptop; do not start them without being asked.
