"""The training options the seed study relies on, on a tiny made-up dataset."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from newsrec.config import get_config
from newsrec.features.text import NewsFeatures

ROOT = Path(__file__).resolve().parents[1]


def _study():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("seed_study", ROOT / "scripts" / "seed_study.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def tiny(monkeypatch):
    pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    ids = np.array([f"N{i}" for i in range(30)])
    feat = NewsFeatures(news_ids=ids, embeddings=rng.normal(size=(30, 384)).astype(np.float32),
                        category_ids=rng.integers(0, 3, 30), categories=np.array(["a", "b", "c"]),
                        id_index={n: i for i, n in enumerate(ids)})
    rows = pd.DataFrame({
        "history": [list(rng.choice(ids, 4)) for _ in range(40)],
        "impression_news": [list(rng.choice(ids, 6, replace=False)) for _ in range(40)],
        "impression_labels": [[1, 0, 0, 0, 0, 0]] * 40,
    })
    cfg = get_config()
    small = {**cfg["models"]["two_tower"], "epochs": 3, "batch_size": 8}
    monkeypatch.setitem(cfg["models"], "two_tower", small)
    return feat, rows, cfg


def _train(tiny, **kwargs):
    from newsrec.models.two_tower import train_two_tower

    feat, rows, cfg = tiny
    return train_two_tower(feat, rows, cfg, verbose=False, **kwargs)


def _items(model, feat):
    from newsrec.models.two_tower import TwoTowerRecommender

    return TwoTowerRecommender(model, feat).item_vecs


def test_a_seed_repeats_and_another_seed_differs(tiny):
    a, again, other = (_items(_train(tiny, seed=s), tiny[0]) for s in (1, 1, 2))
    np.testing.assert_array_equal(a, again)
    assert not np.allclose(a, other)


def test_looking_at_every_epoch_does_not_change_the_model(tiny):
    """The study scores a validation day after each epoch, so this must be free of side effects."""
    feat = tiny[0]
    seen = []
    watched = _train(tiny, seed=1,
                     on_epoch=lambda n, m: seen.append((n, m.training, _items(m, feat))))
    plain = _train(tiny, seed=1)
    assert [(n, training) for n, training, _ in seen] == [(1, False), (2, False), (3, False)]
    np.testing.assert_array_equal(_items(watched, feat), _items(plain, feat))
    np.testing.assert_array_equal(seen[-1][2], _items(plain, feat))


def test_the_training_length_is_the_best_mean_and_the_shorter_on_a_tie():
    pick = _study().pick_epochs
    assert pick({"1": [0.5, 0.7, 0.6], "2": [0.5, 0.5, 0.7]}) == 3
    assert pick({"1": [0.5, 0.6, 0.6]}) == 2


def test_the_saved_study_followed_its_protocol():
    study, saved = _study(), json.loads((ROOT / "docs" / "seed_study.json").read_text())
    assert saved["epochs"] == study.pick_epochs(saved["validation_auc_by_epoch"])
    assert set(saved["dev"]) == {str(s) for s in study.REPORT_SEEDS}
    assert not set(study.TUNE_SEEDS) & set(study.REPORT_SEEDS)
    auc = [row["auc"] for row in saved["dev"].values()]
    assert saved["dev_mean"]["auc"] == pytest.approx(np.mean(auc), abs=6e-5)
    assert saved["dev_sd"]["auc"] == pytest.approx(np.std(auc, ddof=1), abs=6e-5)
