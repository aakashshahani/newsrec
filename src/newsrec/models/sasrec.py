"""Content-based SASRec: a self-attentive sequential recommender for MIND.

Classic SASRec learns an embedding per item id and predicts the next item from the causal
transformer over a user's click sequence. On MIND that would walk straight back into the
cold-start trap, because most items and users at eval time are new. So this variant feeds
the transformer the *content* vector of each clicked article (frozen text embedding +
category), and scores candidates by their content vector too. The sequence model captures
order and recency, "what will this user read next given the arc of what they just read,"
while staying defined for brand-new articles.

Training is next-item prediction: at each position in a user's sequence, the article that
actually came next should outscore sampled negatives.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from newsrec.config import Config, get_config
from newsrec.features.text import NewsFeatures
from newsrec.models.base import Recommender

# --------------------------------------------------------------------------- model

class SASRecBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.ln1 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(dim, dim)
        )
        self.ln2 = nn.LayerNorm(dim)

    def forward(self, x, attn_mask, key_padding_mask):
        a, _ = self.attn(x, x, x, attn_mask=attn_mask,
                         key_padding_mask=key_padding_mask, need_weights=False)
        x = self.ln1(x + a)
        return self.ln2(x + self.ff(x))


class ContentSASRec(nn.Module):
    def __init__(
        self,
        text_embeddings: np.ndarray,
        category_ids: np.ndarray,
        n_categories: int,
        dim: int = 64,
        max_len: int = 50,
        n_blocks: int = 2,
        n_heads: int = 2,
        dropout: float = 0.2,
        cat_dim: int = 16,
    ):
        super().__init__()
        n, d = text_embeddings.shape
        self.pad_idx = n
        self.max_len = max_len

        text = np.vstack([text_embeddings, np.zeros((1, d), dtype=np.float32)])
        self.text = nn.Embedding.from_pretrained(torch.from_numpy(text), freeze=True)
        cat = np.concatenate([category_ids, [n_categories]]).astype(np.int64)
        self.register_buffer("cat_of", torch.from_numpy(cat))
        self.cat_emb = nn.Embedding(n_categories + 1, cat_dim, padding_idx=n_categories)

        self.item_proj = nn.Linear(d + cat_dim, dim)
        self.pos_emb = nn.Embedding(max_len, dim)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [SASRecBlock(dim, n_heads, dropout) for _ in range(n_blocks)]
        )
        self.dim = dim

    def item_vec(self, idx: torch.Tensor) -> torch.Tensor:
        text = self.text(idx)
        cat = self.cat_emb(self.cat_of[idx])
        return self.item_proj(torch.cat([text, cat], dim=-1))

    def encode(self, seq: torch.Tensor) -> torch.Tensor:
        """seq: (B, L) padded with pad_idx -> per-position output (B, L, dim)."""
        b, L = seq.shape
        pad_mask = seq == self.pad_idx                       # (B, L) True = pad
        pos = torch.arange(L, device=seq.device).clamp_max(self.max_len - 1)
        x = self.item_vec(seq) + self.pos_emb(pos)[None, :, :]
        x = self.dropout(x)
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=seq.device), 1)
        # a fully padded row would make attention nan; the loss masks those out anyway
        for blk in self.blocks:
            x = blk(x, attn_mask=causal, key_padding_mask=pad_mask)
        return torch.nan_to_num(x)


# --------------------------------------------------------------------------- data

class SequenceDataset(Dataset):
    """One padded click sequence per user; targets are the shifted-by-one next items."""

    def __init__(self, sequences: list[np.ndarray], pad_idx: int, max_len: int):
        self.sequences = sequences
        self.pad_idx = pad_idx
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, i: int):
        seq = self.sequences[i][-(self.max_len + 1):]   # keep room for the shift
        inp = np.full(self.max_len, self.pad_idx, dtype=np.int64)
        tgt = np.full(self.max_len, self.pad_idx, dtype=np.int64)
        s = seq[:-1][-self.max_len:]
        t = seq[1:][-self.max_len:]
        inp[: len(s)] = s
        tgt[: len(t)] = t
        return inp, tgt


def build_user_sequences(behaviors, feat: NewsFeatures) -> list[np.ndarray]:
    """Longest click history per user, mapped to item indices, kept in click order."""
    idx = feat.id_index
    longest: dict[str, list[str]] = {}
    for row in behaviors.itertuples(index=False):
        cur = longest.get(row.user_id)
        if cur is None or len(row.history) > len(cur):
            longest[row.user_id] = list(row.history)
    seqs = []
    for hist in longest.values():
        arr = np.array([idx[n] for n in hist if n in idx], dtype=np.int64)
        if len(arr) >= 2:                                    # need at least one transition
            seqs.append(arr)
    return seqs


# --------------------------------------------------------------------------- train

def train_sasrec(
    feat: NewsFeatures, behaviors_train, cfg: Config | None = None, verbose: bool = True
) -> ContentSASRec:
    cfg = cfg or get_config()
    p = cfg["models"]["sasrec"]
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    model = ContentSASRec(
        feat.embeddings, feat.category_ids, feat.n_categories,
        dim=p["embedding_dim"], max_len=p["max_len"],
        n_blocks=p["n_blocks"], n_heads=p["n_heads"], dropout=p["dropout"],
    )
    seqs = build_user_sequences(behaviors_train, feat)
    if verbose:
        print(f"  user sequences: {len(seqs):,}")

    ds = SequenceDataset(seqs, model.pad_idx, p["max_len"])
    loader = DataLoader(ds, batch_size=p["batch_size"], shuffle=True, drop_last=True)
    n_items = len(feat.news_ids)
    n_neg = 4

    opt = torch.optim.Adam(model.parameters(), lr=p["lr"])
    model.train()
    for epoch in range(p["epochs"]):
        total, count = 0.0, 0
        for inp, tgt in loader:
            opt.zero_grad()
            out = model.encode(inp)                          # (B, L, d)
            valid = tgt != model.pad_idx                     # (B, L)

            pos_vec = model.item_vec(tgt)                    # (B, L, d)
            pos_logit = (out * pos_vec).sum(-1)              # (B, L)

            # negatives shared per sequence, cheap and effective
            neg_idx = torch.from_numpy(rng.integers(0, n_items, size=(inp.size(0), n_neg)))
            neg_vec = model.item_vec(neg_idx)                # (B, K, d)
            neg_logit = torch.einsum("bld,bkd->blk", out, neg_vec)  # (B, L, K)

            logits = torch.cat([pos_logit.unsqueeze(-1), neg_logit], dim=-1)  # (B, L, 1+K)
            loss_pos = F.cross_entropy(
                logits[valid], torch.zeros(valid.sum(), dtype=torch.long)
            )
            loss_pos.backward()
            opt.step()
            total += loss_pos.item() * int(valid.sum())
            count += int(valid.sum())
        if verbose:
            print(f"  epoch {epoch + 1}/{p['epochs']}  loss={total / max(count, 1):.4f}")
    model.eval()
    return model


# --------------------------------------------------------------------------- serve

class SASRecRecommender(Recommender):
    name = "sasrec"

    def __init__(self, model: ContentSASRec, feat: NewsFeatures):
        self.model = model
        self.feat = feat
        self.id_index = feat.id_index
        self.max_len = model.max_len
        with torch.no_grad():
            all_idx = torch.arange(len(feat.news_ids))
            self.item_vecs = model.item_vec(all_idx).numpy().astype(np.float32)

    def _query(self, history) -> np.ndarray:
        rows = [self.id_index[n] for n in history if n in self.id_index]
        if not rows:
            return np.zeros(self.item_vecs.shape[1], dtype=np.float32)
        rows = rows[-self.max_len:]
        seq = np.full(self.max_len, self.model.pad_idx, dtype=np.int64)
        seq[: len(rows)] = rows
        with torch.no_grad():
            out = self.model.encode(torch.from_numpy(seq)[None, :])[0]   # (L, d)
        return out[len(rows) - 1].numpy()                                # last real step

    def score(self, user_id, history, candidates) -> np.ndarray:
        q = self._query(history)
        rows = [self.id_index.get(c, -1) for c in candidates]
        out = np.zeros(len(candidates), dtype=np.float32)
        known = [i for i, r in enumerate(rows) if r >= 0]
        if known:
            out[known] = self.item_vecs[[rows[i] for i in known]] @ q
        return out
