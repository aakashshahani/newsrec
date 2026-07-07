"""Streamlit dashboard: try the recommender live and read the offline results.

Run with:  streamlit run src/newsrec/dashboard/app.py

Two tabs. "Try it" builds a click history (from a real dev user or a hand-picked set of
articles), calls the same RecommenderService the API uses, and shows the ranked articles
with the reason behind each one plus the serving latency. "Results" renders the offline
leaderboard and the A/B simulation so the modeling story sits next to the demo.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/ on path

from newsrec.config import get_config
from newsrec.data.loader import read_processed
from newsrec.serving.service import RecommenderService


@st.cache_resource
def _service() -> RecommenderService:
    return RecommenderService()


@st.cache_data
def _dev_users() -> pd.DataFrame:
    cfg = get_config()
    beh = read_processed(cfg, "behaviors", "dev")
    beh = beh[beh["history"].map(len) >= 5]
    return beh.sample(min(200, len(beh)), random_state=0).reset_index(drop=True)


@st.cache_data
def _results() -> dict:
    path = get_config().paths.artifacts / "results.json"
    return json.loads(path.read_text()) if path.exists() else {}


@st.cache_data
def _ab_results() -> dict:
    path = get_config().paths.artifacts / "ab_results.json"
    return json.loads(path.read_text()) if path.exists() else {}


st.set_page_config(page_title="NewsRec", layout="wide")
st.title("NewsRec: news recommendation on MIND")

tab_try, tab_results = st.tabs(["Try it", "Results"])

with tab_try:
    svc = _service()
    meta = svc.meta
    users = _dev_users()

    st.caption("Pick a real dev user and see what the two-tower retriever recommends next.")
    i = st.selectbox("dev user", range(len(users)),
                     format_func=lambda i: f"{users.iloc[i].user_id}  "
                                           f"({len(users.iloc[i].history)} articles read)")
    row = users.iloc[i]
    history = list(row.history)
    top_k = st.slider("how many recommendations", 5, 20, 10)

    with st.expander("this user's reading history", expanded=False):
        for h in history[-15:]:
            title, cat = meta.get(h, (h, "?"))
            st.write(f"- [{cat}] {title}")

    resp = svc.recommend(history, top_k=top_k, use_cache=False)
    c1, c2, c3 = st.columns(3)
    c1.metric("latency", f"{resp.latency_ms:.1f} ms")
    c2.metric("cold start", "yes" if resp.cold_start else "no")
    c3.metric("articles indexed", f"{svc.ann.index.ntotal:,}")

    st.subheader("Recommended")
    st.dataframe(
        pd.DataFrame([
            {"category": it.category, "title": it.title,
             "score": round(it.score, 3), "why": it.reason}
            for it in resp.items
        ]),
        use_container_width=True, hide_index=True,
    )

with tab_results:
    st.subheader("Offline leaderboard (MINDsmall dev)")
    res = _results()
    if res:
        st.dataframe(pd.DataFrame(res.values()), use_container_width=True, hide_index=True)
    else:
        st.info("Run scripts/train_baselines.py and scripts/train_two_tower.py first.")

    st.subheader("A/B simulation")
    ab = _ab_results()
    if ab:
        for name, r in ab.items():
            st.markdown(f"**{name}**")
            st.json(r)
    else:
        st.info("Run scripts/run_ab_test.py to populate this.")
