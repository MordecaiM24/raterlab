"""The reproduce-from-traces path: `raterlab report` must work from
ratings.jsonl + data/ alone — no API keys, no network."""

import json
from pathlib import Path

import pytest

from raterlab.datasets import label_to_json, load_attributes

DATA = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture()
def synthetic_run(tmp_path):
    """Fabricate a plausible ratings.jsonl: each fake rater echoes a human
    annotator (or gold) with light deterministic corruption."""
    if not DATA.exists():
        pytest.skip("data directory not present")
    import random

    rng = random.Random(0)
    attrs = load_attributes(DATA)
    rows = []
    for a in attrs:
        for m_i, (model, persona) in enumerate(
            [("m1", "neutral"), ("m1", "terse"), ("m2", "neutral"), ("m2", "terse")]
        ):
            for it in a.items:
                src = list(it["human"].values()) or [it["gold"]]
                label = src[m_i % len(src)]
                if label is not None and rng.random() < 0.15:
                    label = None  # simulate a parse failure
                rows.append({
                    "rater": f"{model}/{persona}", "backend": "x", "model": model,
                    "persona": persona, "attr": a.key, "item": it["id"],
                    "label": label_to_json(label),
                })
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    with (run_dir / "ratings.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return run_dir


def test_report_builds_offline(synthetic_run):
    from raterlab.report import build_report

    results = build_report(synthetic_run, DATA, n_boot=50)
    assert (synthetic_run / "results.json").exists()
    assert (synthetic_run / "forest.png").exists()
    assert (synthetic_run / "report.md").exists()
    cells = results["three_by_three"]
    assert len(cells) == 8
    for c in cells:
        assert "model_model" in c
        assert "human_model" in c
    # echo-raters should agree with humans far above chance
    for c in cells:
        assert c["human_model"]["alpha"] > 0.3, c["attr"]
