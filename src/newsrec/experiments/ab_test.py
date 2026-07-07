"""A/B simulation comparing two recommendation strategies on logged MIND impressions.

Design choices that matter, and that an interviewer will ask about:

* Randomization unit is the user, not the impression. A user is assigned to one arm by a
  hash of their id, so all of their impressions get the same strategy. That mirrors a real
  A/B test and avoids the leakage you get from splitting a single user across arms.

* The outcome is click@1 via replay: for each impression the strategy ranks the candidates
  that were actually shown, and we score a "click" if the top-ranked candidate is one the
  user really clicked. Because we only ever re-rank the logged candidate set, this is an
  honest counterfactual estimate rather than a fantasy about items that were never shown.

* We report not just which CTR is higher but whether the gap is real: a two-proportion
  z-test, a 95% confidence interval on the lift, and the sample size that would be needed
  to detect the observed effect at 80% power. That last number is the difference between
  "we saw a bump" and "we can trust the bump."
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import (
    confint_proportions_2indep,
    proportion_effectsize,
    proportions_ztest,
)

from newsrec.models.base import Recommender


def _arm(user_id: str) -> str:
    h = int(hashlib.md5(user_id.encode()).hexdigest(), 16)
    return "A" if h % 2 == 0 else "B"


def _click_at_1(rec: Recommender, rows: list) -> tuple[int, int]:
    """Return (clicks, impressions) under click@1 replay for a set of impressions."""
    clicks = 0
    n = 0
    for row in rows:
        cands = row.impression_news
        labels = np.asarray(row.impression_labels, dtype=int)
        if len(cands) == 0 or labels.sum() == 0:
            continue
        scores = np.asarray(rec.score(row.user_id, list(row.history), list(cands)), dtype=float)
        top = int(np.argmax(scores))
        clicks += int(labels[top] == 1)
        n += 1
    return clicks, n


@dataclass
class ABResult:
    strategy_a: str
    strategy_b: str
    ctr_a: float
    ctr_b: float
    n_a: int
    n_b: int
    abs_lift: float
    rel_lift_pct: float
    lift_ci95: tuple[float, float]
    z_stat: float
    p_value: float
    significant_05: bool
    n_per_arm_for_80pct_power: int

    def pretty(self) -> str:
        star = "significant" if self.significant_05 else "not significant"
        return (
            f"A = {self.strategy_a:12s} CTR={self.ctr_a:.4f}  (n={self.n_a:,})\n"
            f"B = {self.strategy_b:12s} CTR={self.ctr_b:.4f}  (n={self.n_b:,})\n"
            f"absolute lift = {self.abs_lift:+.4f}   relative = {self.rel_lift_pct:+.1f}%\n"
            f"95% CI on lift = [{self.lift_ci95[0]:+.4f}, {self.lift_ci95[1]:+.4f}]\n"
            f"z = {self.z_stat:.3f}   p = {self.p_value:.4g}   -> {star} at alpha=0.05\n"
            f"sample needed per arm for 80% power = {self.n_per_arm_for_80pct_power:,}"
        )


def run_ab_test(
    rec_a: Recommender,
    rec_b: Recommender,
    behaviors_dev: pd.DataFrame,
    limit: int | None = None,
) -> ABResult:
    df = behaviors_dev if limit is None else behaviors_dev.head(limit)
    arms = df["user_id"].map(_arm)
    rows_a = list(df[arms == "A"].itertuples(index=False))
    rows_b = list(df[arms == "B"].itertuples(index=False))

    ca, na = _click_at_1(rec_a, rows_a)
    cb, nb = _click_at_1(rec_b, rows_b)

    ctr_a = ca / max(na, 1)
    ctr_b = cb / max(nb, 1)

    z, p = proportions_ztest([cb, ca], [nb, na])   # test B vs A
    lo, hi = confint_proportions_2indep(cb, nb, ca, na, method="wald")

    # sample size to detect the observed effect at 80% power, alpha 0.05
    effect = abs(proportion_effectsize(ctr_b, ctr_a))
    if effect > 0:
        n_needed = int(np.ceil(NormalIndPower().solve_power(
            effect_size=effect, alpha=0.05, power=0.80, alternative="two-sided")))
    else:
        n_needed = -1

    return ABResult(
        strategy_a=rec_a.name,
        strategy_b=rec_b.name,
        ctr_a=ctr_a,
        ctr_b=ctr_b,
        n_a=na,
        n_b=nb,
        abs_lift=ctr_b - ctr_a,
        rel_lift_pct=100.0 * (ctr_b - ctr_a) / ctr_a if ctr_a > 0 else float("nan"),
        lift_ci95=(float(lo), float(hi)),
        z_stat=float(z),
        p_value=float(p),
        significant_05=bool(p < 0.05),
        n_per_arm_for_80pct_power=n_needed,
    )


def result_dict(r: ABResult) -> dict:
    d = asdict(r)
    d["lift_ci95"] = list(r.lift_ci95)
    return d
