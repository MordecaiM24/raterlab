"""Krippendorff's alpha for arbitrary rater subsets, with bootstrap CIs.

Implements the coincidence-matrix formulation (Krippendorff 2019, ch. 12),
which supports any number of raters, missing data, and pluggable distance
metrics:

- nominal: delta = 0 if equal else 1
- ordinal: squared difference of cumulative marginal ranks
- interval: squared difference of numeric values
- masi: 1 - MASI similarity between label sets (Passonneau 2006), for
  multi-label attributes

Validated in tests against the ``krippendorff`` reference package, NLTK's
``AnnotationTask`` (MASI), and a hand-computed toy example.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

Value = object  # hashable label; frozenset for multilabel


# ---------------------------------------------------------------- distances

def masi_similarity(a: frozenset, b: frozenset) -> float:
    if not a and not b:
        return 1.0
    inter = len(a & b)
    union = len(a | b)
    jaccard = inter / union if union else 1.0
    if a == b:
        m = 1.0
    elif a <= b or b <= a:
        m = 2 / 3
    elif inter:
        m = 1 / 3
    else:
        m = 0.0
    return jaccard * m


def masi_distance(a: frozenset, b: frozenset) -> float:
    return 1.0 - masi_similarity(a, b)


# ---------------------------------------------------------------- alpha core

@dataclass
class AlphaResult:
    alpha: float
    n_items: int
    n_pairable: int  # items with >= 2 ratings
    ci_low: float | None = None
    ci_high: float | None = None

    def __str__(self) -> str:
        s = f"alpha={self.alpha:.3f}"
        if self.ci_low is not None:
            s += f" [{self.ci_low:.3f}, {self.ci_high:.3f}]"
        return s + f" (n={self.n_pairable})"


def _units_from_matrix(data: list[list[Value | None]]) -> list[list[Value]]:
    """Transpose rater-by-item matrix into per-item value lists, dropping
    missing ratings and items with fewer than two ratings."""
    if not data:
        return []
    n_items = len(data[0])
    units = []
    for u in range(n_items):
        vals = [row[u] for row in data if row[u] is not None]
        if len(vals) >= 2:
            units.append(vals)
    return units


def _delta_fn(level: str, units: list[list[Value]]):
    if level == "nominal":
        return lambda c, k: 0.0 if c == k else 1.0
    if level == "interval":
        return lambda c, k: (float(c) - float(k)) ** 2
    if level == "masi":
        return masi_distance
    if level == "ordinal":
        # marginal frequencies n_c over all pairable values
        freq: dict[Value, float] = {}
        for vals in units:
            for v in vals:
                freq[v] = freq.get(v, 0) + 1
        order = sorted(freq)

        def delta(c, k):
            if c == k:
                return 0.0
            lo, hi = (c, k) if order.index(c) < order.index(k) else (k, c)
            i, j = order.index(lo), order.index(hi)
            s = sum(freq[order[g]] for g in range(i, j + 1))
            return (s - (freq[lo] + freq[hi]) / 2) ** 2

        return delta
    raise ValueError(f"unknown level: {level}")


def krippendorff_alpha(
    data: list[list[Value | None]],
    level: str = "nominal",
) -> AlphaResult:
    """``data`` is a rater-by-item matrix with None for missing ratings.

    Levels: nominal | ordinal | interval | masi.
    """
    n_items_total = len(data[0]) if data else 0
    units = _units_from_matrix(data)
    return _alpha_from_units(units, level, n_items_total)


def _alpha_from_units(units: list[list[Value]], level: str, n_items_total: int) -> AlphaResult:
    if not units:
        return AlphaResult(float("nan"), n_items_total, 0)
    delta = _delta_fn(level, units)

    # observed disagreement: within-unit pairs, weighted 1/(m_u - 1)
    # expected disagreement: across the pooled coincidence marginals
    values: dict[Value, float] = {}
    for vals in units:
        for v in vals:
            values[v] = values.get(v, 0) + 1
    n_total = sum(values.values())

    d_o = 0.0
    for vals in units:
        m = len(vals)
        s = 0.0
        for i in range(m):
            for j in range(i + 1, m):
                s += delta(vals[i], vals[j])
        d_o += (2 * s) / (m - 1)  # ordered pairs / (m-1)
    d_o /= n_total

    vlist = list(values)
    d_e = 0.0
    for i, c in enumerate(vlist):
        for k in vlist[i + 1:]:
            d_e += values[c] * values[k] * delta(c, k)
    d_e = 2 * d_e / (n_total * (n_total - 1))

    if d_e == 0:
        # no expected disagreement (single observed value): alpha undefined;
        # report 1.0 when observed disagreement is also zero
        alpha = 1.0 if d_o == 0 else float("nan")
    else:
        alpha = 1.0 - d_o / d_e
    return AlphaResult(alpha, n_items_total, len(units))


def bootstrap_alpha(
    data: list[list[Value | None]],
    level: str = "nominal",
    n_boot: int = 1000,
    seed: int = 7,
    ci: float = 0.95,
) -> AlphaResult:
    """Item-level nonparametric bootstrap: resample items (columns) with
    replacement, recompute alpha, take percentile CI."""
    res = krippendorff_alpha(data, level)
    units = _units_from_matrix(data)
    if len(units) < 3 or math.isnan(res.alpha):
        return res
    rng = random.Random(seed)
    stats = []
    n = len(units)
    for _ in range(n_boot):
        sample = [units[rng.randrange(n)] for _ in range(n)]
        a = _alpha_from_units(sample, level, n).alpha
        if not math.isnan(a):
            stats.append(a)
    stats.sort()
    lo_q = (1 - ci) / 2
    res.ci_low = stats[int(lo_q * len(stats))]
    res.ci_high = stats[min(len(stats) - 1, int((1 - lo_q) * len(stats)))]
    return res


# ----------------------------------------------------- cross-group alpha

def _cross_units(
    data_a: list[list[Value | None]],
    data_b: list[list[Value | None]],
) -> list[tuple[list[Value], list[Value]]]:
    n_items = len(data_a[0]) if data_a else 0
    units = []
    for u in range(n_items):
        va = [row[u] for row in data_a if row[u] is not None]
        vb = [row[u] for row in data_b if row[u] is not None]
        if va and vb:
            units.append((va, vb))
    return units


def _cross_alpha_from_units(units, level: str) -> float:
    if not units:
        return float("nan")
    pooled = [va + vb for va, vb in units]
    delta = _delta_fn(level, pooled)
    # observed: mean distance over cross-group pairs
    num = den = 0.0
    for va, vb in units:
        for x in va:
            for y in vb:
                num += delta(x, y)
                den += 1
    d_o = num / den
    # expected: combined-pool coincidence marginals, as in pooled alpha
    values: dict[Value, float] = {}
    for vals in pooled:
        for v in vals:
            values[v] = values.get(v, 0) + 1
    n = sum(values.values())
    vlist = list(values)
    d_e = 0.0
    for i, c in enumerate(vlist):
        for k in vlist[i + 1:]:
            d_e += values[c] * values[k] * delta(c, k)
    d_e = 2 * d_e / (n * (n - 1))
    if d_e == 0:
        return 1.0 if d_o == 0 else float("nan")
    return 1.0 - d_o / d_e


def cross_alpha(
    data_a: list[list[Value | None]],
    data_b: list[list[Value | None]],
    level: str = "nominal",
    n_boot: int = 1000,
    seed: int = 7,
    ci: float = 0.95,
) -> AlphaResult:
    """Alpha-style agreement between two rater groups (e.g. humans vs models).

    Observed disagreement is averaged over cross-group pairs only; expected
    disagreement uses the combined pool's coincidence marginals (the same
    chance baseline pooled alpha would use). With one rater per group this
    reduces exactly to 2-rater Krippendorff alpha.
    """
    units = _cross_units(data_a, data_b)
    n_items = len(data_a[0]) if data_a else 0
    res = AlphaResult(_cross_alpha_from_units(units, level), n_items, len(units))
    if len(units) >= 3 and not math.isnan(res.alpha) and n_boot:
        rng = random.Random(seed)
        stats = []
        n = len(units)
        for _ in range(n_boot):
            sample = [units[rng.randrange(n)] for _ in range(n)]
            a = _cross_alpha_from_units(sample, level)
            if not math.isnan(a):
                stats.append(a)
        stats.sort()
        lo_q = (1 - ci) / 2
        res.ci_low = stats[int(lo_q * len(stats))]
        res.ci_high = stats[min(len(stats) - 1, int((1 - lo_q) * len(stats)))]
    return res


# ------------------------------------------------------- pairwise agreement

def pairwise_agreement_matrix(
    data: dict[str, list[Value | None]],
    level: str = "nominal",
) -> dict[tuple[str, str], float]:
    """Mean per-item agreement (1 - distance) for every rater pair, over items
    both rated. For nominal this is raw percent agreement."""
    units_all = list(zip(*data.values())) if data else []
    # build delta over the pooled distribution for ordinal comparability
    pooled = [[v for v in row if v is not None] for row in units_all]
    pooled = [u for u in pooled if len(u) >= 2]
    delta = _delta_fn(level, pooled) if pooled else None
    # normalize ordinal/interval distances to [0, 1] by the max observed delta
    max_d = 1.0
    if level in ("ordinal", "interval") and pooled:
        vals = {v for u in pooled for v in u}
        max_d = max((delta(c, k) for c in vals for k in vals if c != k), default=1.0) or 1.0
    out = {}
    names = list(data)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            sims = []
            for va, vb in zip(data[a], data[b]):
                if va is not None and vb is not None:
                    sims.append(1.0 - delta(va, vb) / max_d)
            if sims:
                out[(a, b)] = sum(sims) / len(sims)
    return out


def error_decomposition(
    data: dict[str, list[Value | None]],
    gold: list[Value | None],
    level: str = "nominal",
) -> dict:
    """Where gold exists: split rater-pool error into systematic (majority of
    the pool is wrong the same way) vs idiosyncratic (individual raters wrong,
    pool majority right / split).

    Returns per-item classification counts and the shared-error rate:
    P(rater pool majority wrong | any error), the quantity that makes
    ensemble agreement a biased reliability estimator when high.
    """
    from collections import Counter

    n_items = len(gold)
    names = list(data)
    counts = {"all_correct": 0, "systematic": 0, "idiosyncratic": 0, "split": 0}
    items = {"systematic": [], "idiosyncratic": [], "split": []}
    for u in range(n_items):
        g = gold[u]
        if g is None:
            continue
        votes = [(r, data[r][u]) for r in names if data[r][u] is not None]
        if len(votes) < 2:
            continue
        wrong = [(r, v) for r, v in votes if v != g]
        if not wrong:
            counts["all_correct"] += 1
            continue
        if len(wrong) <= len(votes) / 2:
            counts["idiosyncratic"] += 1
            items["idiosyncratic"].append(u)
            continue
        # majority wrong: same wrong label (systematic) or scattered (split)?
        top = Counter(v for _, v in wrong).most_common(1)[0][1]
        if top > len(votes) / 2:
            counts["systematic"] += 1
            items["systematic"].append(u)
        else:
            counts["split"] += 1
            items["split"].append(u)
    n_err = counts["systematic"] + counts["idiosyncratic"] + counts["split"]
    return {
        "counts": counts,
        "items": items,
        "n_scored": counts["all_correct"] + n_err,
        "shared_error_rate": counts["systematic"] / n_err if n_err else float("nan"),
    }
