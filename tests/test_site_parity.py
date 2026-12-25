"""The browser demo must rank like the Python model.

The site ships the two-tower's item vectors and user-encoder weights (site/data) and ranks in
JavaScript (site/model.js). These tests load the same exported weights into the Python
scorer the API uses and compare: against check.json (what the exporter wrote), and against
the JavaScript itself under node on random, long and empty histories. Scores must agree
within 1e-4 at every rank; ids may only differ where scores are tied within that tolerance.
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from newsrec.models.two_tower_scorer import TwoTowerScorer, top_k

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "site" / "data"
TOL = 1e-4


def _site_scorer(data_dir=DATA):
    model = json.loads((data_dir / "model.json").read_text())
    catalog = json.loads((data_dir / "catalog.json").read_text())
    d = model["dim"]
    s = TwoTowerScorer.__new__(TwoTowerScorer)
    s.item_vecs = np.fromfile(data_dir / "vectors.bin", dtype="<f4").reshape(-1, d)
    s.news_ids = np.array(catalog["ids"])
    s.id_index = {n: i for i, n in enumerate(catalog["ids"])}
    s._Wp = np.array(model["Wp"]).reshape(d, d)
    s._bp = np.array(model["bp"])
    s._q = np.array(model["q"])
    return s, np.array(model["mean"], dtype=np.float32), catalog


def _python_ranking(s, mean, history, k=10):
    u = s._user_vector(history) if history else mean
    scores = s.item_vecs @ u
    order = top_k(scores, k, skip=[s.id_index[n] for n in history])
    return [str(s.news_ids[i]) for i in order], scores[order], scores


def _assert_same_ranking(ids, scores, exp_ids, exp_scores, all_scores, index):
    assert len(ids) == len(exp_ids)
    assert np.allclose(scores, exp_scores, atol=TOL), (scores, exp_scores)
    for j, (got, want) in enumerate(zip(ids, exp_ids, strict=True)):
        # a different id at rank j is only fine if the Python model scores it as a tie
        assert got == want or abs(all_scores[index[got]] - exp_scores[j]) < TOL, (j, got, want)


def test_check_json_matches_the_python_scorer_on_the_exported_weights():
    s, mean, _ = _site_scorer()
    check = json.loads((DATA / "check.json").read_text())
    ids, scores, all_scores = _python_ranking(s, mean, check["history"])
    _assert_same_ranking(check["top10"], np.array(check["scores"]), ids, scores,
                         all_scores, s.id_index)


def test_top_k_breaks_ties_by_index_and_skips():
    scores = np.array([1.0, 3.0, 2.0, 3.0, 3.0])
    assert top_k(scores, 3) == [1, 3, 4]
    assert top_k(scores, 3, skip=[3]) == [1, 4, 2]
    many = np.random.default_rng(0).integers(0, 3, 1000).astype(float)  # lots of ties
    assert top_k(many, 1000) == sorted(range(1000), key=lambda i: (-many[i], i))


def _run_node(data_dir, histories, tmp_path):
    node = shutil.which("node")
    if node is None:
        if os.environ.get("NEWSREC_REQUIRE_NODE"):
            pytest.fail("node is required for the site parity test")
        pytest.skip("node not installed")
    path = tmp_path / "histories.json"
    path.write_text(json.dumps(histories))
    out = subprocess.run([node, str(ROOT / "tests" / "site_parity.mjs"), str(data_dir), str(path)],
                         capture_output=True, text=True, check=True, timeout=120)
    return json.loads(out.stdout)


def test_javascript_ranks_like_python_on_many_histories(tmp_path):
    s, mean, catalog = _site_scorer()
    rng = np.random.default_rng(0)
    ids = catalog["ids"]
    check = json.loads((DATA / "check.json").read_text())
    histories = [[], check["history"], [ids[i] for i in rng.choice(len(ids), 200, replace=False)]]
    histories += [[ids[i] for i in rng.choice(len(ids), int(rng.integers(1, 15)), replace=False)]
                  for _ in range(30)]
    for history, js in zip(histories, _run_node(DATA, histories, tmp_path), strict=True):
        exp_ids, exp_scores, all_scores = _python_ranking(s, mean, history)
        _assert_same_ranking(js["top"], np.array(js["scores"]), exp_ids, exp_scores,
                             all_scores, s.id_index)


def test_javascript_breaks_exact_ties_by_id(tmp_path):
    d = 2
    catalog = {"ids": ["N1", "N2", "N3", "N4"], "titles": [""] * 4, "categories": [""] * 4,
               "cold": [0] * 4, "menu": []}
    vecs = np.array([[1, 0], [2, 0], [2, 0], [0, 1]], dtype="<f4")
    model = {"dim": d, "Wp": [0.0] * d * d, "bp": [0.0] * d, "q": [0.0] * d, "mean": [1.0, 0.0]}
    (tmp_path / "catalog.json").write_text(json.dumps(catalog))
    (tmp_path / "model.json").write_text(json.dumps(model))
    (tmp_path / "vectors.bin").write_bytes(vecs.tobytes())
    # N2 and N3 tie exactly; reverse insertion order must not matter
    [js] = _run_node(tmp_path, [[]], tmp_path)
    assert js["top"][:2] == ["N2", "N3"]
    assert top_k(vecs @ np.array([1.0, 0.0], dtype=np.float32), 2) == [1, 2]


def test_the_site_ships_only_a_sample_of_the_dataset():
    # MIND's terms allow public demonstrations, not distributing the dataset
    catalog = json.loads((DATA / "catalog.json").read_text())
    results = json.loads((DATA / "results.json").read_text())
    assert len(catalog["ids"]) == len(set(catalog["ids"])) == results["catalog"]["articles"] < 1000
    assert all(0 <= i < len(catalog["ids"]) for i in catalog["menu"])
    assert (DATA / "vectors.bin").stat().st_size == len(catalog["ids"]) * 64 * 4
