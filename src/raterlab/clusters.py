"""Disagreement clustering: where does the model pool split, or diverge from
humans?

Deliberately simple (TF-IDF -> SVD -> k-means): the goal is exemplars a human
can hand-label, not a clustering contribution. Cluster labels in the report
were assigned by reading the exemplars.
"""

from __future__ import annotations

import json
from pathlib import Path

from .datasets import Attribute, label_from_json
from .stats import masi_distance


def _dispersion(labels: list, level: str) -> float:
    """Mean pairwise distance among a set of labels (0 = unanimous)."""
    vals = [v for v in labels if v is not None]
    if len(vals) < 2:
        return 0.0
    if level == "multilabel":
        dist = masi_distance
    else:
        dist = lambda a, b: 0.0 if a == b else 1.0
    n, s = 0, 0.0
    for i in range(len(vals)):
        for j in range(i + 1, len(vals)):
            s += dist(vals[i], vals[j])
            n += 1
    return s / n


def disagreement_items(
    attrs: list[Attribute],
    ratings: dict[str, dict[str, dict]],
    top_frac: float = 0.35,
) -> list[dict]:
    """Items where the model pool is most split, or where the model consensus
    diverges from the human consensus. Returns scored items."""
    scored = []
    for attr in attrs:
        r = ratings.get(attr.key, {})
        if not r:
            continue
        for it in attr.items:
            model_labels = [
                label_from_json(r[name].get(it["id"]), attr.level) for name in r
            ]
            split = _dispersion(model_labels, attr.level)
            human_labels = list(it["human"].values()) or (
                [it["gold"]] if it["gold"] is not None else []
            )
            cross = 0.0
            if human_labels:
                pairs = [
                    (h, m) for h in human_labels for m in model_labels if m is not None
                ]
                if pairs:
                    if attr.level == "multilabel":
                        cross = sum(masi_distance(h, m) for h, m in pairs) / len(pairs)
                    else:
                        cross = sum(1.0 for h, m in pairs if h != m) / len(pairs)
            score = max(split, cross)
            if score > 0:
                scored.append({
                    "attr": attr.key, "id": it["id"], "text": it["text"],
                    "model_split": round(split, 3),
                    "human_model_dist": round(cross, 3),
                    "score": round(score, 3),
                })
    scored.sort(key=lambda d: -d["score"])
    return scored[: max(10, int(len(scored) * top_frac))]


def cluster_disagreements(items: list[dict], k: int = 6, seed: int = 7) -> list[dict]:
    from sklearn.cluster import KMeans
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    if len(items) < k * 2:
        k = max(2, len(items) // 3)
    texts = [d["text"] for d in items]
    vec = TfidfVectorizer(max_features=4000, stop_words="english",
                          sublinear_tf=True, min_df=2)
    X = vec.fit_transform(texts)
    n_comp = min(50, X.shape[1] - 1, len(items) - 1)
    Xs = TruncatedSVD(n_components=n_comp, random_state=seed).fit_transform(X)
    km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(Xs)
    clusters = []
    for c in range(k):
        members = [d for d, lab in zip(items, km.labels_) if lab == c]
        members.sort(key=lambda d: -d["score"])
        # top TF-IDF terms of the cluster centroid for a first-pass name
        import numpy as np

        idx = [i for i, lab in enumerate(km.labels_) if lab == c]
        centroid = X[idx].mean(axis=0).A1
        terms = [vec.get_feature_names_out()[i] for i in centroid.argsort()[::-1][:6]]
        clusters.append({
            "cluster": c,
            "size": len(members),
            "top_terms": terms,
            "attrs": sorted({m["attr"] for m in members}),
            "exemplars": [
                {k2: m[k2] for k2 in ("attr", "id", "text", "model_split", "human_model_dist")}
                for m in members[:3]
            ],
        })
    clusters.sort(key=lambda d: -d["size"])
    return clusters


def run_clustering(run_dir: Path, attrs: list[Attribute],
                   ratings: dict[str, dict[str, dict]], k: int = 6) -> list[dict]:
    items = disagreement_items(attrs, ratings)
    clusters = cluster_disagreements(items, k=k)
    out = run_dir / "clusters.json"
    out.write_text(json.dumps(clusters, indent=2))
    return clusters
