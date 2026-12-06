"""Download and extract the MIND dataset.

MIND ships as zip files (the original Azure blob revoked public access, so we use the
Recommenders team's Hugging Face mirror). Each split (train/dev) unpacks into a folder
containing behaviors.tsv and news.tsv (plus entity embedding files we don't use here). We
download once, check the zip against a pinned SHA-256, extract, and skip anything already
present so re-runs are cheap.
"""
from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from pathlib import Path

from tqdm import tqdm

from newsrec.config import Config, get_config


class _ProgressBar:
    """Adapter so urllib's reporthook drives a tqdm bar."""

    def __init__(self, name: str):
        self.name = name
        self.bar: tqdm | None = None

    def __call__(self, block_num: int, block_size: int, total_size: int) -> None:
        if self.bar is None:
            self.bar = tqdm(
                total=total_size, unit="B", unit_scale=True, desc=f"download {self.name}"
            )
        downloaded = block_num * block_size
        self.bar.update(min(downloaded, total_size) - self.bar.n)

    def close(self) -> None:
        if self.bar is not None:
            self.bar.close()


def _download_one(url: str, dest_zip: Path) -> None:
    if dest_zip.exists():
        print(f"  already downloaded: {dest_zip.name}")
        return
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    hook = _ProgressBar(dest_zip.name)
    try:
        urllib.request.urlretrieve(url, dest_zip, reporthook=hook)
    finally:
        hook.close()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _verify(zip_path: Path, expected: str | None) -> None:
    """Fail on a zip that doesn't match its pinned hash (and delete it so a re-run
    downloads it again). Variants without a pinned hash are only reported."""
    actual = _sha256(zip_path)
    if expected is None:
        print(f"  no pinned sha256 for {zip_path.name}: {actual}")
        return
    if actual != expected:
        zip_path.unlink()
        raise RuntimeError(
            f"{zip_path.name}: sha256 {actual} does not match the pinned {expected}; "
            "deleted it, re-run to download again"
        )


def _extract_one(zip_path: Path, out_dir: Path) -> None:
    # a fully extracted split always has behaviors.tsv + news.tsv
    if (out_dir / "behaviors.tsv").exists() and (out_dir / "news.tsv").exists():
        print(f"  already extracted: {out_dir.name}/")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)
    print(f"  extracted -> {out_dir.name}/")


def download_mind(cfg: Config | None = None) -> dict[str, Path]:
    """Download and extract every split for the configured MIND variant.

    Returns a mapping of split name -> extracted directory, e.g.
    {"train": .../data/raw/MINDsmall_train, "dev": .../data/raw/MINDsmall_dev}.
    """
    cfg = cfg or get_config()
    cfg.paths.ensure()
    variant = cfg.variant
    urls = cfg.download_urls()
    hashes = cfg["data"].get("sha256", {}).get(variant, {})

    out: dict[str, Path] = {}
    for split, url in urls.items():
        print(f"[{split}] {url}")
        zip_path = cfg.paths.raw / f"MIND{variant}_{split}.zip"
        split_dir = cfg.paths.raw / f"MIND{variant}_{split}"
        _download_one(url, zip_path)
        if not (split_dir / "behaviors.tsv").exists():
            _verify(zip_path, hashes.get(split))
        _extract_one(zip_path, split_dir)
        out[split] = split_dir
    return out


if __name__ == "__main__":
    for split, path in download_mind().items():
        print(f"{split}: {path}")
