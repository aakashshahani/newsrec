"""Train the content-based SASRec sequential model and evaluate it on MIND dev."""
import argparse

import _bootstrap  # noqa: F401

import torch

from newsrec.config import get_config
from newsrec.data.loader import read_processed
from newsrec.eval.harness import evaluate
from newsrec.eval.results import to_markdown, update_results
from newsrec.features.text import load_news_features
from newsrec.models.sasrec import SASRecRecommender, train_sasrec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()

    cfg = get_config()
    if args.epochs is not None:
        cfg["models"]["sasrec"]["epochs"] = args.epochs

    print("loading content features...")
    feat = load_news_features(cfg)
    beh_tr = read_processed(cfg, "behaviors", "train")
    beh_dev = read_processed(cfg, "behaviors", "dev")

    print("\ntraining SASRec...")
    model = train_sasrec(feat, beh_tr, cfg)
    torch.save(model.state_dict(), cfg.paths.artifacts / "sasrec.pt")

    print("\nevaluating on dev...")
    rec = SASRecRecommender(model, feat)
    result = evaluate(rec, beh_dev, k_values=cfg["eval"]["k_values"], limit=args.limit)
    print(result.pretty())

    board = update_results(result, cfg.paths.artifacts / "results.json")
    print("\nleaderboard:\n")
    print(to_markdown(board))


if __name__ == "__main__":
    main()
