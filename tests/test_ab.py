"""A/B replay statistics: click@1 counting, the delta-method variance, and the result fields."""
import numpy as np
import pandas as pd
import pytest

from newsrec.experiments.ab_test import _arm, _ratio_var, _user_click_at_1, run_ab_test
from newsrec.models.base import Recommender


class _Fixed(Recommender):
    name = "fixed"

    def __init__(self, table):
        self.table = table

    def score(self, user_id, history, candidates):
        return np.array([self.table.get(c, 0.0) for c in candidates])


def _rows(*specs):
    return list(pd.DataFrame(
        [{"user_id": u, "history": [], "impression_news": n, "impression_labels": y}
         for u, n, y in specs]
    ).itertuples(index=False))


def test_click_at_1_uses_the_top_ranked_candidate_and_skips_clickless_slates():
    rec = _Fixed({"a": 5.0, "b": 1.0, "c": 0.0})
    rows = _rows(
        ("U1", ["a", "b", "c"], [1, 0, 0]),  # top pick a clicked: hit
        ("U1", ["a", "b", "c"], [0, 1, 0]),  # a not clicked: miss
        ("U2", ["c", "b", "a"], [0, 0, 1]),  # order of the slate doesn't matter: hit
        ("U3", ["a", "b"], [0, 0]),          # no click at all: skipped
    )
    clicks, imps = _user_click_at_1(rec, rows)
    assert clicks.tolist() == [1, 1]
    assert imps.tolist() == [2, 1]


def test_ratio_var_matches_the_binomial_variance_with_one_impression_per_user():
    rng = np.random.default_rng(0)
    c = rng.integers(0, 2, 500).astype(float)
    n = np.ones(500)
    p = c.mean()
    assert _ratio_var(c, n) == pytest.approx(p * (1 - p) / (500 - 1))


def test_ratio_var_by_hand_and_degenerate_cases():
    c = np.array([2.0, 0.0, 1.0])
    n = np.array([2.0, 2.0, 1.0])
    r = 3 / 5
    expected = 3 / 2 * ((2 - 2 * r) ** 2 + (0 - 2 * r) ** 2 + (1 - r) ** 2) / 25
    assert _ratio_var(c, n) == pytest.approx(expected)
    assert np.isnan(_ratio_var(np.array([1.0]), np.array([1.0])))


def test_run_ab_test_reports_each_arm_and_the_lift():
    users = [f"U{i}" for i in range(200)]
    # a is the click for 3 users in 4, b for the rest
    labels = {u: [1, 0] if i % 4 else [0, 1] for i, u in enumerate(users)}
    rows = [{"user_id": u, "history": [], "impression_news": ["a", "b"],
             "impression_labels": labels[u]} for u in users]
    picks_a = _Fixed({"a": 1.0, "b": 0.0})
    picks_b = _Fixed({"a": 0.0, "b": 1.0})
    r = run_ab_test(picks_b, picks_a, pd.DataFrame(rows))
    arm_a = [u for u in users if _arm(u) == "A"]
    arm_b = [u for u in users if _arm(u) == "B"]
    ctr_a = np.mean([labels[u][1] for u in arm_a])
    ctr_b = np.mean([labels[u][0] for u in arm_b])
    assert (r.n_a, r.n_b) == (len(arm_a), len(arm_b))
    assert (r.users_a, r.users_b) == (len(arm_a), len(arm_b))
    assert (r.ctr_a, r.ctr_b) == (pytest.approx(ctr_a), pytest.approx(ctr_b))
    assert r.abs_lift == pytest.approx(ctr_b - ctr_a)
    lo, hi = r.lift_ci95_clustered
    assert lo < r.abs_lift < hi
    assert r.significant_05
