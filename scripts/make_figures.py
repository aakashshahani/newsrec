"""Generate the figures embedded in the README from saved results.

Reads artifacts/results.json, eda_report.json, and ab_results.json and writes PNGs to
assets/. Safe to re-run; regenerates whatever inputs are present.
"""
import json

import _bootstrap  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from newsrec.config import get_config

INK = "#203a43"
ACCENT = "#178a6e"
MUTED = "#9aa7ad"


def _load(path):
    return json.loads(path.read_text()) if path.exists() else None


def model_comparison(cfg, out):
    board = _load(cfg.paths.artifacts / "results.json")
    if not board:
        return
    order = ["popularity", "svd", "als", "sasrec", "reranker", "hybrid", "two_tower"]
    rows = [board[m] for m in order if m in board]
    names = [r["model"].replace("_", "-") for r in rows]
    aucs = [r["auc"] for r in rows]
    colors = [ACCENT if r["model"] == "two_tower" else MUTED for r in rows]

    fig, ax = plt.subplots(figsize=(8, 4.2))
    # bars grow from 0.5 (a coin flip), so their length is the gain over random
    gains = [a - 0.5 for a in aucs]
    bars = ax.bar(names, gains, bottom=0.5, color=colors, edgecolor=INK, linewidth=0.6)
    ax.axhline(0.5, color="#c0392b", lw=1, ls="--", label="random (AUC 0.5)")
    for b, a in zip(bars, aucs, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, a + 0.004, f"{a:.3f}",
                ha="center", va="bottom", fontsize=10, color=INK)
    ax.set_ylim(0.5, 0.70)
    ax.set_ylabel("Dev AUC (higher is better)")
    ax.set_title("Content two-tower clears the ID-based baselines on MINDsmall")
    ax.legend(frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"  wrote {out.name}")


def coldstart(cfg, out):
    eda = _load(cfg.paths.artifacts / "eda_report.json")
    if not eda:
        return
    labels = ["Cold items\n(unseen in train)", "Cold users\n(unseen in train)"]
    vals = [eda["cold_item_rate_dev"] * 100, eda["cold_user_rate_dev"] * 100]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, vals, color=[ACCENT, "#185a9d"], edgecolor=INK, linewidth=0.6)
    for b, v in zip(bars, vals, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%",
                ha="center", va="bottom", fontsize=13, color=INK, fontweight="bold")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Share of dev set (%)")
    ax.set_title("Why cold-start is the whole problem on MIND")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"  wrote {out.name}")


def ab_ctr(cfg, out):
    ab = _load(cfg.paths.artifacts / "ab_results.json")
    if not ab:
        return
    r = ab.get("two_tower_vs_popularity")
    if not r:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    names = ["Popularity\n(arm A)", "Two-tower\n(arm B)"]
    vals = [r["ctr_a"] * 100, r["ctr_b"] * 100]
    bars = ax.bar(names, vals, color=[MUTED, ACCENT], edgecolor=INK, linewidth=0.6)
    for b, v in zip(bars, vals, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}%",
                ha="center", va="bottom", fontsize=13, color=INK, fontweight="bold")
    ax.margins(y=0.12)  # room for the value labels under the title
    ax.set_ylabel("Top pick was a logged click (click@1, %)")
    ax.set_title(f"Offline replay: click@1 {r['abs_lift'] * 100:+.1f} points vs popularity")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"  wrote {out.name}")


def main():
    cfg = get_config()
    assets = cfg.paths.root / "assets"
    assets.mkdir(exist_ok=True)
    model_comparison(cfg, assets / "model_comparison.png")
    coldstart(cfg, assets / "coldstart.png")
    ab_ctr(cfg, assets / "ab_ctr.png")


if __name__ == "__main__":
    main()
