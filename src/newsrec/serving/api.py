"""FastAPI app exposing the recommender.

    POST /recommend   history -> ranked articles with reasons
    GET  /health      liveness plus what's loaded
    GET  /metrics     live p50/p95/p99 latency and cache stats

The heavy objects (item vectors, FAISS index, metadata) load once at startup and are shared
across requests. Run it with:  uvicorn newsrec.serving.api:app --port 8000
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StringConstraints

from newsrec.config import get_config
from newsrec.serving.service import RecommenderService

_service: RecommenderService | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _service
    _service = RecommenderService()
    yield
    _service = None


app = FastAPI(title="NewsRec", version="0.1.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def _invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
    # FastAPI's own answer repeats the input, and crashes on one JSON can't hold (NaN)
    return JSONResponse(status_code=422, content={"detail": [
        {"type": e["type"], "loc": e["loc"], "msg": e["msg"]} for e in exc.errors()]})


class RecommendRequest(BaseModel):
    # bounded: the service over-fetches by the history length and explains each
    # result against every history item, so an unbounded list is unbounded work. Ids are
    # bounded too, because the whole history is the cache key (MIND ids look like N12345).
    history: list[Annotated[str, StringConstraints(max_length=32)]] = Field(
        default_factory=list, max_length=1000,
        description="article ids the user has read, oldest first")
    top_k: int = Field(get_config()["serving"]["api"]["default_top_k"], ge=1, le=100)
    user_id: str | None = Field(None, max_length=64)
    use_cache: bool = True


class RecommendationOut(BaseModel):
    news_id: str
    title: str
    category: str
    score: float
    reason: str


class RecommendOut(BaseModel):
    items: list[RecommendationOut]
    latency_ms: float
    cold_start: bool
    served_from_cache: bool


def _svc() -> RecommenderService:
    assert _service is not None, "service not initialised"
    return _service


@app.post("/recommend", response_model=RecommendOut)
def recommend(req: RecommendRequest) -> RecommendOut:
    resp = _svc().recommend(req.history, top_k=req.top_k, use_cache=req.use_cache)
    return RecommendOut(
        items=[RecommendationOut(**vars(it)) for it in resp.items],
        latency_ms=resp.latency_ms,
        cold_start=resp.cold_start,
        served_from_cache=resp.served_from_cache,
    )


@app.get("/health")
def health() -> dict:
    svc = _svc()
    return {
        "status": "ok",
        "articles_indexed": int(svc.ann.index.ntotal),
        "embedding_dim": svc.ann.dim,
    }


@app.get("/metrics")
def metrics() -> dict:
    svc = _svc()
    return {"latency_ms": svc.latency_percentiles(), "cache": svc.cache_stats()}
