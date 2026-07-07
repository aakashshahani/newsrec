"""Smoke test the FastAPI app end to end.

Needs the trained two-tower bundle + FAISS index in artifacts/, so it is skipped
automatically on a fresh checkout that has not run training yet.
"""
import pytest

from newsrec.config import get_config

pytestmark = pytest.mark.skipif(
    not (get_config().paths.artifacts / "two_tower_bundle.npz").exists(),
    reason="trained artifacts not present; run scripts/train_two_tower.py first",
)


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from newsrec.serving.api import app

    with TestClient(app) as c:      # 'with' runs the lifespan so the service loads
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["articles_indexed"] > 0


def test_recommend_returns_ranked_items(client):
    r = client.post("/recommend", json={"history": [], "top_k": 5})
    assert r.status_code == 200
    body = r.json()
    assert len(body["items"]) == 5
    assert body["cold_start"] is True          # empty history
    scores = [it["score"] for it in body["items"]]
    assert scores == sorted(scores, reverse=True)   # ranked descending
    for it in body["items"]:
        assert {"news_id", "title", "category", "score", "reason"} <= it.keys()


def test_metrics_endpoint(client):
    client.post("/recommend", json={"history": [], "top_k": 3})
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "latency_ms" in r.json()
    assert "cache" in r.json()
