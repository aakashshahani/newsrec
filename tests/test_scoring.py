"""The two-tower's numpy scorer, the metrics against reference implementations, and the two
evaluation paths (per-impression harness and flat grouped layout) agreeing with each other."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from newsrec.eval.grouped import evaluate_rows, impression_users, paired_auc_difference
from newsrec.eval.harness import evaluate
from newsrec.eval.metrics import auc_score, mrr_score, ndcg_score
from newsrec.models.base import Recommender
from newsrec.models.two_tower_scorer import TwoTowerScorer

D, H = 4, 3


@pytest.fixture()
def scorer(tmp_path):
    rng = np.random.default_rng(0)
    path = tmp_path / "bundle.npz"
    np.savez(
        path,
        item_vecs=rng.normal(size=(6, D)).astype(np.float32),
        news_ids=np.array([f"N{i}" for i in range(6)]),
        Wp=rng.normal(size=(H, D)),
        bp=rng.normal(size=H),
        q=rng.normal(size=H),
    )
    return TwoTowerScorer.from_bundle(path)


def _attention_pool(s, ids):
    h = s.item_vecs[[s.id_index[i] for i in ids]].astype(float)
    a = np.tanh(h @ s._Wp.T + s._bp) @ s._q
    w = np.exp(a) / np.exp(a).sum()
    return w @ h


def test_user_vector_is_attention_weighted_not_a_plain_mean(scorer):
    hist = ["N0", "N3", "N5"]
    u = scorer._user_vector(hist)
    assert np.allclose(u, _attention_pool(scorer, hist), atol=1e-5)
    assert not np.allclose(u, scorer.item_vecs[[0, 3, 5]].mean(axis=0), atol=1e-3)


def test_user_vector_skips_unknown_ids_and_is_zero_when_empty(scorer):
    assert np.allclose(scorer._user_vector(["N1", "UNKNOWN", "N2"]),
                       _attention_pool(scorer, ["N1", "N2"]), atol=1e-5)
    assert np.allclose(scorer._user_vector([]), 0.0)
    assert np.allclose(scorer._user_vector(["UNKNOWN"]), 0.0)


def test_single_item_history_is_that_item(scorer):
    assert np.allclose(scorer._user_vector(["N4"]), scorer.item_vecs[4], atol=1e-6)


def test_score_is_dot_product_and_zero_for_unknown_candidates(scorer):
    hist = ["N0", "N1"]
    u = _attention_pool(scorer, hist)
    s = scorer.score("U", hist, ["N2", "NEW", "N5"])
    assert np.allclose(s, [scorer.item_vecs[2] @ u, 0.0, scorer.item_vecs[5] @ u], atol=1e-5)


def test_auc_matches_sklearn_on_random_slates_with_ties():
    rng = np.random.default_rng(1)
    for _ in range(200):
        n = rng.integers(2, 30)
        y = rng.integers(0, 2, n)
        if y.min() == y.max():
            y[0] = 1 - y[0]
        s = rng.integers(0, 5, n).astype(float)  # coarse scores force ties
        assert auc_score(y, s) == pytest.approx(roc_auc_score(y, s))


def test_ndcg_at_small_k_and_mrr_by_hand():
    y = np.array([0, 1, 0, 1])
    s = np.array([0.9, 0.8, 0.1, 0.5])  # ranked: 0, 1, 3, 2
    assert ndcg_score(y, s, 1) == 0.0
    ideal = 1 + 1 / np.log2(3)  # both clicks in the top 2
    assert ndcg_score(y, s, 2) == pytest.approx((1 / np.log2(3)) / ideal)
    assert ndcg_score(y, s, 3) == pytest.approx((1 / np.log2(3) + 1 / np.log2(4)) / ideal)
    # MIND's MRR averages the reciprocal ranks of all clicks: (1/2 + 1/3) / 2
    assert mrr_score(y, s) == pytest.approx((1 / 2 + 1 / 3) / 2)


class _Lookup(Recommender):
    name = "lookup"

    def __init__(self, table):
        self.table = table

    def score(self, user_id, history, candidates):
        return np.array([self.table[(user_id, c)] for c in candidates], dtype=float)


def _synthetic_log(seed=2, n_impr=40):
    rng = np.random.default_rng(seed)
    beh, flat, table = [], [], {}
    for i in range(n_impr):
        user = f"U{rng.integers(0, 8)}"
        n = int(rng.integers(2, 12))
        cands = [f"N{j}" for j in rng.choice(30, n, replace=False)]
        labels = rng.integers(0, 2, n).tolist()
        beh.append({"user_id": user, "history": [], "impression_news": cands,
                    "impression_labels": labels})
        for c, y in zip(cands, labels, strict=True):
            table.setdefault((user, c), float(rng.normal()))
            flat.append({"impression_id": i, "user_id": user, "news_id": c, "label": y,
                         "score": table[(user, c)]})
    return pd.DataFrame(beh), pd.DataFrame(flat), table


def test_harness_and_grouped_paths_agree():
    beh, flat, table = _synthetic_log()
    res = evaluate(_Lookup(table), beh, k_values=(1, 5, 10), coverage_k=3)
    out, aucs = evaluate_rows(flat, flat["score"].to_numpy(), k_values=(1, 5, 10), coverage_k=3)
    assert out["auc"] == pytest.approx(res.auc, abs=1e-4)
    assert out["mrr"] == pytest.approx(res.mrr, abs=1e-4)
    for k in (1, 5, 10):
        assert out[f"ndcg@{k}"] == pytest.approx(res.ndcg[k], abs=1e-4)
    assert out["coverage"] == pytest.approx(res.coverage, abs=1e-4)
    assert len(aucs) == len(beh)
    assert list(impression_users(flat)) == beh["user_id"].tolist()


def test_harness_coverage_by_hand():
    beh = pd.DataFrame([
        {"user_id": "A", "history": [], "impression_news": ["N1", "N2", "N3"],
         "impression_labels": [1, 0, 0]},
        {"user_id": "B", "history": [], "impression_news": ["N3", "N4"],
         "impression_labels": [0, 1]},
    ])
    table = {("A", "N1"): 3.0, ("A", "N2"): 2.0, ("A", "N3"): 1.0,
             ("B", "N3"): 0.5, ("B", "N4"): 2.0}
    res = evaluate(_Lookup(table), beh, coverage_k=1)
    assert res.coverage == pytest.approx(2 / 4)  # N1 and N4 reach a top-1, out of 4 shown
    assert res.n_impressions == 2
    flat = pd.DataFrame(
        [{"impression_id": i, "user_id": u, "news_id": c, "label": y, "score": table[(u, c)]}
         for i, r in beh.iterrows() for u in [r.user_id]
         for c, y in zip(r.impression_news, r.impression_labels, strict=True)]
    )
    out, _ = evaluate_rows(flat, flat["score"].to_numpy(), coverage_k=1)
    assert out["coverage"] == pytest.approx(2 / 4)


def test_paired_difference_of_a_constant_shift_is_that_constant():
    rng = np.random.default_rng(3)
    a = rng.uniform(0.4, 0.7, 200)
    a[5] = np.nan  # dropped from both
    users = np.array([f"U{i % 25}" for i in range(200)])
    out = paired_auc_difference(a, a + 0.02, users, n_boot=200)
    assert out["mean"] == pytest.approx(0.02)
    assert out["ci95"] == pytest.approx([0.02, 0.02])
    assert out["impressions"] == 199
    assert out["users"] == 25
