"""RecommenderService logic on a tiny in-memory model (no trained artifacts needed)."""
import numpy as np

from newsrec.serving.ann import AnnIndex
from newsrec.serving.service import RecommenderService


class _BruteIndex:
    """Stands in for FAISS: exact inner-product search, -1 padded like HNSW."""

    def __init__(self, vecs):
        self.vecs = vecs
        self.ntotal = len(vecs)

    def search(self, q, k):
        s = q @ self.vecs.T
        order = np.argsort(-s, axis=1)[:, :k]
        scores = np.take_along_axis(s, order, axis=1)
        if k > self.ntotal:  # FAISS pads missing neighbours with id -1
            pad = k - self.ntotal
            order = np.pad(order, ((0, 0), (0, pad)), constant_values=-1)
            scores = np.pad(scores, ((0, 0), (0, pad)), constant_values=-np.inf)
        return scores.astype(np.float32), order


class _Rec:
    def __init__(self, ids, vecs):
        self.news_ids = np.array(ids)
        self.item_vecs = vecs
        self.id_index = {n: i for i, n in enumerate(ids)}

    def _user_vector(self, history):
        return self.item_vecs[[self.id_index[h] for h in history]].mean(axis=0)


def _service(n=6):
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(n, 4)).astype(np.float32)
    ids = [f"N{i}" for i in range(n)]
    svc = RecommenderService.__new__(RecommenderService)
    svc.rec = _Rec(ids, vecs)
    svc.ann = AnnIndex(index=_BruteIndex(vecs), news_ids=np.array(ids), dim=4)
    svc.meta = {i: (f"title {i}", "news") for i in ids}
    svc._pop_default = vecs.mean(axis=0)
    svc._init_runtime_state()
    return svc


def test_cache_reports_miss_then_hit():
    svc = _service()
    first = svc.recommend(["N0"], top_k=2)
    second = svc.recommend(["N0"], top_k=2)
    assert first.served_from_cache is False
    assert second.served_from_cache is True
    assert [i.news_id for i in first.items] == [i.news_id for i in second.items]
    assert svc.cache_stats() == {"hits": 1, "misses": 1, "size": 1}


def test_cache_key_includes_top_k():
    svc = _service()
    assert len(svc.recommend(["N0"], top_k=2).items) == 2
    assert len(svc.recommend(["N0"], top_k=3).items) == 3


def test_seen_articles_are_excluded():
    svc = _service()
    out = svc.recommend(["N0", "N1"], top_k=4, use_cache=False)
    ids = [i.news_id for i in out.items]
    assert "N0" not in ids and "N1" not in ids
    assert len(ids) == 4


def test_padded_ann_results_are_dropped():
    # asking for more than the index holds makes FAISS pad with -1; those must
    # not turn into the last article in the id table
    svc = _service(n=3)
    out = svc.recommend([], top_k=10, use_cache=False)
    ids = [i.news_id for i in out.items]
    assert len(ids) == len(set(ids)) == 3


def test_a_cache_hit_reports_its_own_time_and_stays_out_of_the_percentiles():
    svc = _service()
    key = (("N0",), 2)
    svc.recommend(["N0"], top_k=2)
    svc._cache[key].latency_ms = 9_999.0          # as if the first answer had been slow
    hit = svc.recommend(["N0"], top_k=2)
    assert hit.served_from_cache and hit.latency_ms < 1_000
    assert svc._cache[key].latency_ms == 9_999.0  # the stored answer is untouched
    assert svc.latency_percentiles()["n"] == 1
