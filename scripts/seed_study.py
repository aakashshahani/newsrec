"""Choose the training length on a day the model is not reported on, then measure the seeds.

The protocol, fixed before the first dev score was computed:

1. Train on the first five days of the training week and score the sixth (14 November)
   after every epoch. The training length is the one with the best mean validation AUC
   over three seeds. Nothing else is tuned.
2. Retrain on the whole week for that many epochs, once for each of five new seeds, and
   score each model on the dev day exactly once. Report the mean and the spread.

The dev day takes no part in step 1. Results go to docs/seed_study.json as they come.

    python scripts/seed_study.py --device cuda
"""
import argparse
import json
from datetime import UTC, datetime

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from newsrec.config import get_config
from newsrec.data.loader import read_processed
from newsrec.eval.harness import evaluate
from newsrec.features.text import load_news_features

VALIDATION_DAY = "2019-11-14"
MAX_EPOCHS = 12
TUNE_SEEDS = (100, 101, 102)
REPORT_SEEDS = (0, 1, 2, 3, 4)


def pick_epochs(curves: dict[str, list[float]]) -> int:
    """The epoch count with the best mean validation AUC; the shorter one on a tie."""
    return int(np.argmax(np.mean(list(curves.values()), axis=0))) + 1


def main() -> None:
    from newsrec.models.two_tower import TwoTowerRecommender, train_two_tower  # needs torch

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    cfg = get_config()
    out = cfg.paths.root / "docs" / "seed_study.json"
    if out.exists():
        raise SystemExit(f"{out} exists: the dev day is scored once per study.")
    feat = load_news_features(cfg)
    week = read_processed(cfg, "behaviors", "train")
    last_day = week["time"] >= pd.Timestamp(VALIDATION_DAY)
    fit, val = week[~last_day], week[last_day]
    study: dict = {
        "started": datetime.now(UTC).isoformat(timespec="seconds"),
        "fit_impressions": len(fit), "validation_impressions": len(val),
        "validation_day": VALIDATION_DAY, "validation_auc_by_epoch": {}, "dev": {},
    }

    def save() -> None:
        out.write_text(json.dumps(study, indent=2), encoding="utf-8")

    cfg["models"]["two_tower"]["epochs"] = MAX_EPOCHS
    for seed in TUNE_SEEDS:
        curve: list[float] = []

        def score(epoch, model, curve=curve, seed=seed):
            curve.append(round(evaluate(TwoTowerRecommender(model, feat), val).auc, 5))
            print(f"seed {seed}  epoch {epoch}  validation AUC {curve[-1]:.4f}", flush=True)

        train_two_tower(feat, fit, cfg, verbose=False, seed=seed, device=args.device,
                        on_epoch=score)
        study["validation_auc_by_epoch"][str(seed)] = curve

    epochs = study["epochs"] = pick_epochs(study["validation_auc_by_epoch"])
    save()
    print(f"\ntraining length chosen on {VALIDATION_DAY}: {epochs} epochs\n")

    cfg["models"]["two_tower"]["epochs"] = epochs
    dev = read_processed(cfg, "behaviors", "dev")
    for seed in REPORT_SEEDS:
        model = train_two_tower(feat, week, cfg, verbose=False, seed=seed, device=args.device)
        row = evaluate(TwoTowerRecommender(model, feat), dev).as_row()
        study["dev"][str(seed)] = {k: v for k, v in row.items() if k not in ("model", "impr/s")}
        save()
        print(f"seed {seed}  dev {study['dev'][str(seed)]}", flush=True)

    table = pd.DataFrame(study["dev"]).T
    study["dev_mean"] = table.mean().round(4).to_dict()
    study["dev_sd"] = table.std(ddof=1).round(4).to_dict()
    save()
    print("\nmean", study["dev_mean"], "\nsd  ", study["dev_sd"])


if __name__ == "__main__":
    main()
