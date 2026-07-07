"""Run EDA on the parsed MIND data, print it, and save a JSON artifact."""
import json

import _bootstrap  # noqa: F401
from dataclasses import asdict

from newsrec.config import get_config
from newsrec.data.eda import run_eda


def main() -> None:
    cfg = get_config()
    report = run_eda(cfg)
    print(report.pretty())

    out = cfg.paths.artifacts / "eda_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(asdict(report), f, indent=2)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
