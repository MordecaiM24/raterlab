"""The 3x3 comparison and its decompositions, computed from a run directory.

Everything here consumes ``ratings.jsonl`` (LLM labels) + the source data
(human labels), so it is fully recomputable from published traces without
API keys.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from .datasets import Attribute, label_from_json, load_attributes
from .stats import (
    bootstrap_alpha,
    cross_alpha,
    error_decomposition,
    krippendorff_alpha,
    pairwise_agreement_matrix,
)

LEVEL = {"nominal": "nominal", "ordinal": "ordinal", "multilabel": "masi"}


def load_ratings(run_dir: Path) -> dict[str, dict[str, dict]]:
    """{attr_key: {rater_name: {item_id: label}}} (labels canonicalized)."""
    out: dict[str, dict[str, dict]] = defaultdict(lambda: defaultdict(dict))
    path = run_dir / "ratings.jsonl"
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        out[r["attr"]][r["rater"]][r["item"]] = r["label"]
    return out


def _model_matrix(attr: Attribute, ratings: dict[str, dict]) -> tuple[list[str], list[list]]:
    raters = sorted(ratings)
    matrix = []
    for name in raters:
        row = []
        for it in attr.items:
            row.append(label_from_json(ratings[name].get(it["id"]), attr.level))
        matrix.append(row)
    return raters, matrix


def three_by_three(attr: Attribute, ratings: dict[str, dict], n_boot: int = 1000) -> dict:
    level = LEVEL[attr.level]
    model_names, mm = _model_matrix(attr, ratings)
    hh_raters = attr.human_raters
    out: dict = {"attr": attr.key, "level": attr.level, "n_items": len(attr.items)}

    if len(hh_raters) >= 2:
        hmat = attr.label_matrix(hh_raters)
        out["human_human"] = vars(bootstrap_alpha(hmat, level, n_boot))
    if len(model_names) >= 2:
        out["model_model"] = vars(bootstrap_alpha(mm, level, n_boot))
    if hh_raters and model_names:
        hmat = attr.label_matrix(hh_raters)
        out["human_model"] = vars(cross_alpha(hmat, mm, level, n_boot))
    elif model_names and any(it["gold"] is not None for it in attr.items):
        gold_row = [[it["gold"] for it in attr.items]]
        out["human_model"] = vars(cross_alpha(gold_row, mm, level, n_boot))
        out["human_model_is_gold"] = True
    return out


def herding(attr: Attribute, ratings: dict[str, dict], n_boot: int = 1000) -> dict | None:
    """Model-model agreement conditioned on the model majority being right vs
    wrong (needs a gold/consensus reference). High agreement on wrong-majority
    items is the herding signature: consensus without correctness."""
    from collections import Counter

    gold = [it["gold"] for it in attr.items]
    if all(g is None for g in gold):
        return None
    model_names, mm = _model_matrix(attr, ratings)
    level = LEVEL[attr.level]
    right_idx, wrong_idx = [], []
    for u, g in enumerate(gold):
        if g is None:
            continue
        votes = [row[u] for row in mm if row[u] is not None]
        if len(votes) < 2:
            continue
        top, n_top = Counter(votes).most_common(1)[0]
        if n_top <= len(votes) / 2:
            continue  # no majority
        (right_idx if top == g else wrong_idx).append(u)

    def sub_alpha(idx):
        if len(idx) < 5:
            return None
        sub = [[row[u] for u in idx] for row in mm]
        return vars(bootstrap_alpha(sub, level, n_boot))

    return {
        "attr": attr.key,
        "n_majority_right": len(right_idx),
        "n_majority_wrong": len(wrong_idx),
        "mm_alpha_when_majority_right": sub_alpha(right_idx),
        "mm_alpha_when_majority_wrong": sub_alpha(wrong_idx),
    }


def axis_dominance(attr: Attribute, ratings: dict[str, dict]) -> dict:
    """Mean pairwise agreement among model raters, split by whether the pair
    shares the model (persona varies) or shares the persona (model varies).
    If same-model pairs agree far more than same-persona pairs, an 'N personas
    of one model' ensemble is closer to 1 rater than N."""
    level = LEVEL[attr.level]
    model_names, mm = _model_matrix(attr, ratings)
    data = {name: row for name, row in zip(model_names, mm)}
    pairs = pairwise_agreement_matrix(data, level)
    groups = {"same_model_diff_persona": [], "same_persona_diff_model": [],
              "diff_both": []}
    for (a, b), sim in pairs.items():
        ma, pa = a.rsplit("/", 1)
        mb, pb = b.rsplit("/", 1)
        if ma == mb and pa != pb:
            groups["same_model_diff_persona"].append(sim)
        elif pa == pb and ma != mb:
            groups["same_persona_diff_model"].append(sim)
        else:
            groups["diff_both"].append(sim)
    return {
        "attr": attr.key,
        **{k: (sum(v) / len(v) if v else None) for k, v in groups.items()},
        "n_pairs": {k: len(v) for k, v in groups.items()},
    }


def decomposition(attr: Attribute, ratings: dict[str, dict]) -> dict | None:
    gold = [it["gold"] for it in attr.items]
    if all(g is None for g in gold):
        return None
    model_names, mm = _model_matrix(attr, ratings)
    data = {name: row for name, row in zip(model_names, mm)}
    d = error_decomposition(data, gold, LEVEL[attr.level])
    d["attr"] = attr.key
    d["items"] = {k: [attr.items[u]["id"] for u in v] for k, v in d["items"].items()}
    return d


def analyze_run(run_dir: Path, data_dir: Path, n_boot: int = 1000) -> dict:
    attrs = load_attributes(data_dir)
    ratings = load_ratings(run_dir)
    results = {"three_by_three": [], "herding": [], "axis_dominance": [],
               "decomposition": [], "coverage": []}
    for attr in attrs:
        r = ratings.get(attr.key, {})
        if not r:
            continue
        n_rated = sum(1 for m in r.values() for v in m.values() if v is not None)
        results["coverage"].append({
            "attr": attr.key, "raters": len(r),
            "rated": n_rated, "expected": len(r) * len(attr.items),
        })
        results["three_by_three"].append(three_by_three(attr, r, n_boot))
        h = herding(attr, r, n_boot)
        if h:
            results["herding"].append(h)
        results["axis_dominance"].append(axis_dominance(attr, r))
        d = decomposition(attr, r)
        if d:
            results["decomposition"].append(d)
    return results
