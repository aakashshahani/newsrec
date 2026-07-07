"""Download MINDsmall and parse it into Parquet. Safe to re-run."""
import _bootstrap  # noqa: F401  (adds src/ to sys.path)

from newsrec.config import get_config
from newsrec.data.loader import build_processed


def main() -> None:
    cfg = get_config()
    print(f"MIND variant: {cfg.variant}")
    print(f"raw dir:      {cfg.paths.raw}")
    print(f"processed:    {cfg.paths.processed}\n")
    build_processed(cfg)
    print("\ndone.")


if __name__ == "__main__":
    main()
