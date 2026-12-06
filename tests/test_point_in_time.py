"""Point-in-time ranking features never see the outcome they're used to predict."""
import numpy as np
import pandas as pd
import pytest

from newsrec.features.point_in_time import explode, time_features


def _behaviors(rows):
    return pd.DataFrame(
        [
            {"impression_id": i, "user_id": "U1", "time": pd.Timestamp(t), "impression_news": news,
             "impression_labels": labels}
            for i, (t, news, labels) in enumerate(rows, start=1)
        ]
    )


TRAIN = _behaviors([
    ("2019-11-09 08:00", ["A", "B"], [1, 0]),
    ("2019-11-09 10:00", ["A", "B"], [1, 0]),
    ("2019-11-10 08:00", ["A", "C"], [0, 1]),
])
DEV = _behaviors([
    ("2019-11-15 08:00", ["A", "C", "D"], [0, 1, 0]),
    ("2019-11-15 09:00", ["C", "D"], [1, 0]),
])


def _frame():
    ex_tr, ex_dev = explode(TRAIN, "train"), explode(DEV, "dev")
    return ex_tr, pd.concat([ex_tr, ex_dev], ignore_index=True)


def test_a_rows_own_click_is_not_counted():
    ex_tr, rows = _frame()
    f = time_features(rows, ex_tr, "frozen")
    # A was clicked at 08:00 and 10:00. At 08:00 nothing earlier exists; at 10:00 only the
    # 08:00 click does. The leaky version would say 2 clicks for both.
    assert np.expm1(f.loc[0, "pop_log"]) == pytest.approx(0)
    assert np.expm1(f.loc[2, "pop_log"]) == pytest.approx(1)
    assert f.loc[0, "is_cold_item"] == 1 and f.loc[2, "is_cold_item"] == 0
    assert f.loc[2, "age_hours"] == 2


def test_leaky_version_counts_the_label():
    ex_tr, rows = _frame()
    f = time_features(rows, ex_tr, "leaky")
    assert np.expm1(f.loc[0, "pop_log"]) == pytest.approx(2)     # includes this very click


def test_frozen_dev_sees_training_totals_only():
    ex_tr, rows = _frame()
    f = time_features(rows, ex_tr, "frozen")
    dev = rows["split"].eq("dev").to_numpy()
    c_second = np.flatnonzero(dev & rows["news_id"].eq("C").to_numpy())[1]
    # dev's own 08:00 click is not seen
    assert np.expm1(f.loc[c_second, "pop_log"]) == pytest.approx(1)
    d_first = np.flatnonzero(dev & rows["news_id"].eq("D").to_numpy())[0]
    assert f.loc[d_first, "is_cold_item"] == 1


def test_live_dev_sees_earlier_dev_clicks():
    ex_tr, rows = _frame()
    f = time_features(rows, ex_tr, "live")
    dev = rows["split"].eq("dev").to_numpy()
    c_rows = np.flatnonzero(dev & rows["news_id"].eq("C").to_numpy())
    assert np.expm1(f.loc[c_rows[0], "pop_log"]) == 1   # train click only
    assert np.expm1(f.loc[c_rows[1], "pop_log"]) == 2   # plus dev's 08:00 click
    d_second = np.flatnonzero(dev & rows["news_id"].eq("D").to_numpy())[1]
    assert f.loc[d_second, "is_cold_item"] == 0 and f.loc[d_second, "age_hours"] == 1


def test_static_features_category_fit_and_rank():
    from types import SimpleNamespace

    from newsrec.features.point_in_time import static_features
    from newsrec.models.base import Recommender

    class _ScoreIsIndex(Recommender):
        def score(self, user_id, history, candidates):
            return np.arange(len(candidates), dtype=float)

    feat = SimpleNamespace(news_ids=np.array(["A", "B", "C", "H1", "H2"]),
                           category_ids=np.array([1, 2, 3, 1, 1]))
    beh = pd.DataFrame([{"user_id": "U1", "history": ["H1", "H2"],
                         "impression_news": ["A", "B", "C"], "impression_labels": [1, 0, 0]}])
    tt, cat_match, cat_frac, hist_len, rank = static_features(beh, _ScoreIsIndex(), feat).T
    assert list(tt) == [0, 1, 2]
    assert list(cat_match) == [1, 0, 0]          # only A shares a category with the history
    assert list(cat_frac) == [1, 0, 0]           # both history articles are category 1
    assert list(hist_len) == [2, 2, 2]
    assert list(rank) == [1, 0.5, 0]             # C scored highest, so it ranks first
