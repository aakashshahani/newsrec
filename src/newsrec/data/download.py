"""Download and extract the MIND dataset.

MIND ships as a set of public zip files on Azure blob storage. Each split
(train/dev) unpacks into a folder containing behaviors.tsv and news.tsv (plus
entity embedding files we don't use here). We download once, extract, and skip
anything already present so re-runs are cheap.
"""
from __future__ import annotations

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

    out: dict[str, Path] = {}
    for split, url in urls.items():
        print(f"[{split}] {url}")
        zip_path = cfg.paths.raw / f"MIND{variant}_{split}.zip"
        split_dir = cfg.paths.raw / f"MIND{variant}_{split}"
        _download_one(url, zip_path)
        _extract_one(zip_path, split_dir)
        out[split] = split_dir
    return out


if __name__ == "__main__":
    for split, path in download_mind().items():
        print(f"{split}: {path}")
