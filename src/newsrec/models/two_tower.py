"""Two-tower content-based retriever, the model that answers MIND's cold-start problem.

Item tower:  article text embedding + category  ->  MLP  ->  d-dim item vector.
User tower:  attention-pool the item vectors of the articles a user has read  ->  d-dim.
Score:       dot(user, item).

Because the item tower reads content, it produces a vector for any article, including one
that never appeared in training. That is the whole reason this beats SVD/ALS on MIND. It
also means item vectors can be precomputed once and dropped into a FAISS index for
sub-millisecond retrieval, which the serving layer relies on.

Training follows the standard news-recommendation recipe: for each clicked article, sample
a few non-clicked articles from the same impression and train the positive to win a softmax
over that small candidate set (NPA/NRMS-style in-impression negatives).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from newsrec.config import Config, get_config
from newsrec.features.text import NewsFeatures
from newsrec.models.base import Recommender


# --------------------------------------------------------------------------- model

class AdditiveAttention(nn.Module):
    """Learns which articles in a history matter most, NRMS-style."""

    def __init__(self, dim: int, hidden: int = 64):
        super().__init__()
        self.proj = nn.Linear(dim, hidden)
        self.query = nn.Linear(hidden, 1, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: (B, L, dim)   mask: (B, L) with 1 for real items, 0 for padding
        scores = self.query(torch.tanh(self.proj(x))).squeeze(-1)  # (B, L)
        scores = scores.masked_fill(mask == 0, float("-inf"))
        weights = torch.softmax(scores, dim=1)
        weights = torch.nan_to_num(weights)          # rows with no history -> 0
        return torch.bmm(weights.unsqueeze(1), x).squeeze(1)       # (B, dim)


class TwoTowerModel(nn.Module):
    def __init__(
        self,
        text_embeddings: np.ndarray,   # (N, D) frozen sentence embeddings
        category_ids: np.ndarray,      # (N,) category index per article
        n_categories: int,
        out_dim: int = 64,
        hidden: tuple[int, ...] = (256, 128),
        cat_dim: int = 16,
    ):
        super().__init__()
        n, d = text_embeddings.shape
        self.pad_idx = n  # extra final row = padding

        text = np.vstack([text_embeddings, np.zeros((1, d), dtype=np.float32)])
        self.text = nn.Embedding.from_pretrained(torch.from_numpy(text), freeze=True)

        cat = np.concatenate([category_ids, [n_categories]]).astype(np.int64)  # pad cat
        self.register_buffer("cat_of", torch.from_numpy(cat))
        self.cat_emb = nn.Embedding(n_categories + 1, cat_dim, padding_idx=n_categories)

        layers: list[nn.Module] = []
        in_dim = d + cat_dim
        for h in hidden:
            layers += [nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(0.2)]
            in_dim = h
        layers.append(nn.Linear(in_dim, out_dim))
        self.item_mlp = nn.Sequential(*layers)

        self.user_attn = AdditiveAttention(out_dim)
        self.out_dim = out_dim

    def encode_items(self, idx: torch.Tensor) -> torch.Tensor:
        """idx of any shape -> (..., out_dim) item vectors."""
        text = self.text(idx)
        cat = self.cat_emb(self.cat_of[idx])
        return self.item_mlp(torch.cat([text, cat], dim=-1))

    def encode_user(self, history: torch.Tensor) -> torch.Tensor:
        mask = (history != self.pad_idx).float()
        hist_vecs = self.encode_items(history)              # (B, L, d)
        return self.user_attn(hist_vecs, mask)              # (B, d)

    def forward(self, history: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        user = self.encode_user(history)                    # (B, d)
        cand = self.encode_items(candidates)                # (B, C, d)
        return torch.bmm(cand, user.unsqueeze(2)).squeeze(2)  # (B, C)


# --------------------------------------------------------------------------- data

@dataclass
class _Sample:
    history: np.ndarray      # (L,) item indices (already truncated)
    pos: int                 # positive item index
    neg_pool: np.ndarray     # candidate negatives (item indices) from same impression


class ImpressionDataset(Dataset):
    """One training example per (impression, clicked article), negatives sampled fresh."""

    def __init__(self, samples: list[_Sample], pad_idx: int, max_len: int, npratio: int, seed: int):
        self.samples = samples
        self.pad_idx = pad_idx
        self.max_len = max_len
        self.npratio = npratio
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def _pad(self, hist: np.ndarray) -> np.ndarray:
        hist = hist[-self.max_len:]
        out = np.full(self.max_len, self.pad_idx, dtype=np.int64)
        out[: len(hist)] = hist
        return out

    def __getitem__(self, i: int):
        s = self.samples[i]
        if len(s.neg_pool) >= self.npratio:
            negs = self.rng.choice(s.neg_pool, self.npratio, replace=False)
        else:
            negs = self.rng.choice(s.neg_pool, self.npratio, replace=True)
        candidates = np.concatenate([[s.pos], negs]).astype(np.int64)
        return self._pad(s.history), candidates


def _build_samples(behaviors, feat: NewsFeatures, pad_idx: int) -> list[_Sample]:
    idx = feat.id_index
    samples: list[_Sample] = []
    for row in behaviors.itertuples(index=False):
        hist = np.array([idx[n] for n in row.history if n in idx], dtype=np.int64)
        pos, neg = [], []
        for nid, lab in zip(row.impression_news, row.impression_labels):
            j = idx.get(nid)
            if j is None:
                continue
            (pos if lab == 1 else neg).append(j)
        if not pos or not neg:
            continue
        neg_pool = np.array(neg, dtype=np.int64)
        for p in pos:
            samples.append(_Sample(hist, p, neg_pool))
    return samples


# --------------------------------------------------------------------------- train

def train_two_tower(
    feat: NewsFeatures,
    behaviors_train,
    cfg: Config | None = None,
    verbose: bool = True,
) -> TwoTowerModel:
    cfg = cfg or get_config()
    p = cfg["models"]["two_tower"]
    torch.manual_seed(cfg.seed)

    model = TwoTowerModel(
        text_embeddings=feat.embeddings,
        category_ids=feat.category_ids,
        n_categories=feat.n_categories,
        out_dim=p["embedding_dim"],
        hidden=tuple(cfg["models"]["two_tower"]["hidden"]),
    )
    samples = _build_samples(behaviors_train, feat, model.pad_idx)
    if verbose:
        print(f"  training samples: {len(samples):,}")

    ds = ImpressionDataset(samples, model.pad_idx, cfg["models"]["sasrec"]["max_len"],
                           p["negatives"], cfg.seed)
    loader = DataLoader(ds, batch_size=p["batch_size"], shuffle=True, drop_last=True)

    opt = torch.optim.Adam(model.parameters(), lr=p["lr"])
    model.train()
    for epoch in range(p["epochs"]):
        total, n = 0.0, 0
        for hist, cand in loader:
            opt.zero_grad()
            logits = model(hist, cand)                      # (B, C), col 0 = positive
            loss = F.cross_entropy(logits, torch.zeros(len(logits), dtype=torch.long))
            loss.backward()
            opt.step()
            total += loss.item() * len(logits)
            n += len(logits)
        if verbose:
            print(f"  epoch {epoch + 1}/{p['epochs']}  loss={total / max(n, 1):.4f}")
    model.eval()
    return model


# --------------------------------------------------------------------------- serve

class TwoTowerRecommender(Recommender):
    """Wraps a trained model for eval and serving.

    Precomputes every item vector once (that matrix is also what the FAISS index is built
    from), and reimplements the user attention pooling in numpy so scoring an impression is
    a handful of small matmuls with no torch overhead.
    """

    name = "two_tower"

    def __init__(self, model: TwoTowerModel, feat: NewsFeatures):
        self.news_ids = feat.news_ids
        self.id_index = feat.id_index
        with torch.no_grad():
            all_idx = torch.arange(len(feat.news_ids))
            self.item_vecs = model.encode_items(all_idx).numpy().astype(np.float32)  # (N, d)
            # pull attention params out for a numpy user encoder
            self._Wp = model.user_attn.proj.weight.detach().numpy()   # (h, d)
            self._bp = model.user_attn.proj.bias.detach().numpy()     # (h,)
            self._q = model.user_attn.query.weight.detach().numpy()[0]  # (h,)

    # -- serving bundle: numpy-only, no torch needed to load ------------------

    def save_bundle(self, path) -> None:
        np.savez(
            path,
            item_vecs=self.item_vecs,
            news_ids=self.news_ids,
            Wp=self._Wp, bp=self._bp, q=self._q,
        )

    @classmethod
    def from_bundle(cls, path) -> "TwoTowerRecommender":
        obj = cls.__new__(cls)
        z = np.load(path, allow_pickle=True)
        obj.item_vecs = z["item_vecs"].astype(np.float32)
        obj.news_ids = z["news_ids"]
        obj.id_index = {nid: i for i, nid in enumerate(obj.news_ids)}
        obj._Wp, obj._bp, obj._q = z["Wp"], z["bp"], z["q"]
        return obj

    def _user_vector(self, history) -> np.ndarray:
        rows = [self.id_index[n] for n in history if n in self.id_index]
        if not rows:
            return np.zeros(self.item_vecs.shape[1], dtype=np.float32)
        h = self.item_vecs[rows]                                   # (L, d)
        a = np.tanh(h @ self._Wp.T + self._bp) @ self._q           # (L,)
        w = np.exp(a - a.max())
        w /= w.sum()
        return (w[:, None] * h).sum(axis=0)                        # (d,)

    def score(self, user_id, history, candidates) -> np.ndarray:
        u = self._user_vector(history)
        rows = [self.id_index.get(c, -1) for c in candidates]
        out = np.zeros(len(candidates), dtype=np.float32)
        known = [i for i, r in enumerate(rows) if r >= 0]
        if known:
            mat = self.item_vecs[[rows[i] for i in known]]         # (k, d)
            out[known] = mat @ u
        return out
