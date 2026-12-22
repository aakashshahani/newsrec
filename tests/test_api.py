"""The FastAPI app end to end, on a tiny synthetic model.

Builds a real serving bundle and FAISS index over 40 random article vectors in a temp
directory, so the whole serving path (bundle loading without pickle, HNSW search, metadata,
the HTTP layer) runs in CI without the MIND dataset or a trained model.
"""
import numpy as np
import pandas as pd
import pytest

from newsrec.config import Config, get_config

N, DIM = 40, 8


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    pytest.importorskip("faiss")
    from fastapi.testclient import TestClient

    from newsrec.serving import api, service
    from newsrec.serving.ann import build_index, save_index

    root = tmp_path_factory.mktemp("newsrec")
    raw = dict(get_config().raw)
    raw["artifacts_dir"] = str(root / "artifacts")
    raw["data"] = {**raw["data"], "processed_dir": str(root / "processed")}
    cfg = Config(raw)
    cfg.paths.ensure()

    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(N, DIM)).astype(np.float32)
    ids = np.array([f"N{i}" for i in range(N)])
    np.savez(
        cfg.paths.artifacts / "two_tower_bundle.npz",
        item_vecs=vecs, news_ids=ids,
        Wp=rng.normal(size=(DIM, DIM)).astype(np.float32),
        bp=np.zeros(DIM, np.float32), q=rng.normal(size=DIM).astype(np.float32),
    )
    save_index(build_index(vecs, ids, hnsw_m=8), cfg)
    news = pd.DataFrame({"news_id": ids, "title": [f"title {i}" for i in range(N)],
                         "category": "news"})
    for split in cfg.download_urls():
        news.to_parquet(cfg.paths.processed / f"news_{cfg.variant}_{split}.parquet")

    mp = pytest.MonkeyPatch()
    mp.setattr(service, "get_config", lambda: cfg)
    with TestClient(api.app) as c:      # 'with' runs the lifespan so the service loads
        yield c
    mp.undo()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "articles_indexed": N, "embedding_dim": DIM}


def test_cold_start_returns_ranked_items(client):
    r = client.post("/recommend", json={"history": [], "top_k": 5})
    assert r.status_code == 200
    body = r.json()
    assert len(body["items"]) == 5
    assert body["cold_start"] is True          # empty history
    scores = [it["score"] for it in body["items"]]
    assert scores == sorted(scores, reverse=True)   # ranked descending
    for it in body["items"]:
        assert {"news_id", "title", "category", "score", "reason"} <= it.keys()


def test_history_is_personalized_and_excluded(client):
    history = ["N1", "N2", "N3"]
    body = client.post("/recommend", json={"history": history, "top_k": 10}).json()
    assert body["cold_start"] is False
    ids = [it["news_id"] for it in body["items"]]
    assert len(ids) == 10 and not set(ids) & set(history)
    assert all(it["reason"].startswith("Because you read: title ") for it in body["items"])


def test_unknown_ids_count_as_cold(client):
    body = client.post("/recommend", json={"history": ["nope"], "top_k": 3}).json()
    assert body["cold_start"] is True


@pytest.mark.parametrize("payload", [
    {"history": [], "top_k": 0},
    {"history": [], "top_k": 101},
    {"history": ["N1"] * 1001},
    {"history": ["N" * 10_000]},          # one huge id would sit in the cache key
    {"history": [], "user_id": "U" * 65},
])
def test_rejects_out_of_bounds_requests(client, payload):
    assert client.post("/recommend", json=payload).status_code == 422


def test_metrics_endpoint(client):
    client.post("/recommend", json={"history": [], "top_k": 3})
    r = client.get("/metrics")
    assert r.status_code == 200
    assert r.json()["latency_ms"]["n"] > 0
    assert r.json()["cache"]["size"] > 0


@pytest.mark.parametrize("body", ['{"top_k": NaN}', '{"top_k": 1e999}',
                                  '{"history": ["\\ud800"]}', "[" * 9999])
def test_input_json_cannot_repeat_is_refused_not_a_crash(client, body):
    r = client.post("/recommend", content=body, headers={"Content-Type": "application/json"})
    assert r.status_code in (400, 422)


def test_made_up_ids_do_not_fill_the_cache(client):
    size = lambda: client.get("/metrics").json()["cache"]["size"]  # noqa: E731
    client.post("/recommend", json={"history": ["N1"], "top_k": 7})
    before = size()
    answers = [client.post("/recommend", json={"history": ["N1", f"fake{i}"], "top_k": 7}).json()
               for i in range(5)]
    assert size() == before and all(a["served_from_cache"] for a in answers)


def test_someone_who_read_everything_gets_an_empty_list(client):
    r = client.post("/recommend", json={"history": [f"N{i}" for i in range(N)], "top_k": 100})
    assert r.status_code == 200 and r.json()["items"] == []
