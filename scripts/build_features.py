"""Compute and cache content features (text embeddings + category ids) for all news."""
import argparse

import _bootstrap  # noqa: F401

from newsrec.config import get_config
from newsrec.features.text import build_news_features


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="recompute even if cached")
    args = ap.parse_args()

    cfg = get_config()
    print(f"text model: {cfg['features']['text_model']}")
    build_news_features(cfg, force=args.force)
    print("done.")


if __name__ == "__main__":
    main()
