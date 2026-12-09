"""A/B simulation comparing two recommendation strategies on logged MIND impressions.

Design choices that matter, and that an interviewer will ask about:

* Randomization unit is the user, not the impression. A user is assigned to one arm by a
  hash of their id, so all of their impressions get the same strategy. That mirrors a real
  A/B test and avoids the leakage you get from splitting a single user across arms.

* The outcome is click@1 via replay: for each impression the strategy ranks the candidates
  that were actually shown, and we score a "click" if the top-ranked candidate is one the
  user really clicked. Because we only ever re-rank the logged candidate set, this is an
  honest counterfactual estimate rather than a fantasy about items that were never shown.

* We report not just which click@1 rate is higher but whether the gap is real: a
  two-proportion z-test and a 95% confidence interval on the lift. The sample size for 80%
  power is computed from the observed effect, so it adds nothing beyond the interval.
  (The ``ctr_*`` fields hold click@1 on logged slates, not a live click-through rate.)

* Because the user is the randomization unit, a user's impressions are not independent
  draws, and the plain z-test above (which counts impressions) understates the variance.
  The ``*_clustered`` fields redo the test at the user level with the delta method for a
  ratio metric (total clicks / total impressions per arm), which is the variance a real
  experimentation platform would report.
"""
from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import stats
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


def _user_click_at_1(rec: Recommender, rows: list) -> tuple[np.ndarray, np.ndarray]:
    """Per-user (clicks, impressions) under click@1 replay, as aligned arrays."""
    per_user: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for row in rows:
        cands = row.impression_news
        labels = np.asarray(row.impression_labels, dtype=int)
        if len(cands) == 0 or labels.sum() == 0:
            continue
        scores = np.asarray(rec.score(row.user_id, list(row.history), list(cands)), dtype=float)
        top = int(np.argmax(scores))
        acc = per_user[row.user_id]
        acc[0] += int(labels[top] == 1)
        acc[1] += 1
    if not per_user:
        return np.zeros(0), np.zeros(0)
    arr = np.array(list(per_user.values()), dtype=float)
    return arr[:, 0], arr[:, 1]


def _click_at_1(rec: Recommender, rows: list) -> tuple[int, int]:
    """Return (clicks, impressions) under click@1 replay for a set of impressions."""
    c, n = _user_click_at_1(rec, rows)
    return int(c.sum()), int(n.sum())


def _ratio_var(clicks: np.ndarray, imps: np.ndarray) -> float:
    """Delta-method variance of sum(clicks) / sum(imps), with users as the unit."""
    k = len(imps)
    if k < 2 or imps.sum() == 0:
        return float("nan")
    r = clicks.sum() / imps.sum()
    resid = clicks - r * imps
    return float(k / (k - 1) * np.sum(resid ** 2) / imps.sum() ** 2)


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
    users_a: int = 0
    users_b: int = 0
    lift_ci95_clustered: tuple[float, float] = (float("nan"), float("nan"))
    z_stat_clustered: float = float("nan")
    p_value_clustered: float = float("nan")
    significant_05_clustered: bool = False

    def pretty(self) -> str:
        star = "significant" if self.significant_05 else "not significant"
        return (
            f"A = {self.strategy_a:12s} CTR={self.ctr_a:.4f}  (n={self.n_a:,})\n"
            f"B = {self.strategy_b:12s} CTR={self.ctr_b:.4f}  (n={self.n_b:,})\n"
            f"absolute lift = {self.abs_lift:+.4f}   relative = {self.rel_lift_pct:+.1f}%\n"
            f"95% CI on lift = [{self.lift_ci95[0]:+.4f}, {self.lift_ci95[1]:+.4f}]\n"
            f"z = {self.z_stat:.3f}   p = {self.p_value:.4g}   -> {star} at alpha=0.05\n"
            f"user-clustered: 95% CI = [{self.lift_ci95_clustered[0]:+.4f}, "
            f"{self.lift_ci95_clustered[1]:+.4f}]   z = {self.z_stat_clustered:.3f}   "
            f"p = {self.p_value_clustered:.4g}   ({self.users_a:,} / {self.users_b:,} users)\n"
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

    ua_c, ua_n = _user_click_at_1(rec_a, rows_a)
    ub_c, ub_n = _user_click_at_1(rec_b, rows_b)
    ca, na = int(ua_c.sum()), int(ua_n.sum())
    cb, nb = int(ub_c.sum()), int(ub_n.sum())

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

    se_c = float(np.sqrt(_ratio_var(ub_c, ub_n) + _ratio_var(ua_c, ua_n)))
    if np.isfinite(se_c) and se_c > 0:
        z_c = (ctr_b - ctr_a) / se_c
        p_c = float(2 * stats.norm.sf(abs(z_c)))
        ci_c = (ctr_b - ctr_a - 1.96 * se_c, ctr_b - ctr_a + 1.96 * se_c)
    else:
        z_c, p_c, ci_c = float("nan"), float("nan"), (float("nan"), float("nan"))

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
        users_a=len(ua_n),
        users_b=len(ub_n),
        lift_ci95_clustered=(float(ci_c[0]), float(ci_c[1])),
        z_stat_clustered=float(z_c),
        p_value_clustered=p_c,
        significant_05_clustered=bool(p_c < 0.05),
    )


def result_dict(r: ABResult) -> dict:
    d = asdict(r)
    d["lift_ci95"] = list(r.lift_ci95)
    d["lift_ci95_clustered"] = list(r.lift_ci95_clustered)
    return d
