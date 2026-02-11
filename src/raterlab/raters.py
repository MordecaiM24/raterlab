"""Rater harness: build prompts, call models through llmgate, parse labels.

A *rater* is (backend model, persona). The original design called for a
temperature axis as well; the CLI backends used here do not expose sampling
temperature, so the grid is model x persona and this limitation is reported
in the note.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from .datasets import Attribute, label_to_json, parse_label
from .llmgate import Gate, GateError, Request
from .rubrics import PERSONAS, RUBRICS


@dataclass(frozen=True)
class Rater:
    backend: str
    model: str
    persona: str

    @property
    def name(self) -> str:
        return f"{self.model}/{self.persona}"


def build_prompt(rater: Rater, attr: Attribute, items: list[dict]) -> str:
    rubric = RUBRICS[attr.key]
    lines = [PERSONAS[rater.persona], "", rubric, "", (
        "Rate each item below independently. Reply with ONLY a JSON object "
        "mapping item id to label, no other text. Example shape: "
        '{"%s": <label>, ...}' % items[0]["id"]
    ), "", "Items:"]
    for it in items:
        lines.append(f"[{it['id']}] {it['text']}")
        lines.append("")
    return "\n".join(lines)


def _extract_json(text: str) -> dict | None:
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start : i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def _coerce(raw, attr: Attribute):
    """Parse a model-provided label; return None if outside the domain."""
    try:
        label = parse_label(raw, attr.level)
    except (ValueError, SyntaxError, TypeError):
        return None
    if label is None:
        return None
    if attr.level == "multilabel":
        if not all(v in attr.domain for v in label):
            return None
        return label
    if attr.level == "ordinal":
        return label if str(label) in attr.domain else None
    # nominal: tolerate case differences on string domains
    for d in attr.domain:
        if str(label).lower() == d.lower():
            return d
    return None


def rate_attribute(
    gate: Gate,
    rater: Rater,
    attr: Attribute,
    batch_size: int = 10,
) -> dict[str, object]:
    """Return {item_id: label|None} for every item of the attribute."""
    out: dict[str, object] = {}
    pending = list(attr.items)
    rounds = 0
    while pending and rounds < 3:
        size = max(1, batch_size // (2**rounds))
        failed: list[dict] = []
        for i in range(0, len(pending), size):
            batch = pending[i : i + size]
            prompt = build_prompt(rater, attr, batch)
            tags = {"rater": rater.name, "attr": attr.key, "round": rounds,
                    "items": [b["id"] for b in batch]}
            try:
                resp = gate.call(Request(rater.backend, rater.model, prompt, tags))
            except GateError:
                failed.extend(batch)
                continue
            obj = _extract_json(resp.text) or {}
            for it in batch:
                label = _coerce(obj.get(it["id"]), attr)
                if label is None and it["id"] not in obj:
                    failed.append(it)  # missing: re-ask in a smaller batch
                elif label is None:
                    failed.append(it)  # invalid label: re-ask
                else:
                    out[it["id"]] = label
        pending = failed
        rounds += 1
    for it in pending:  # exhausted retries
        out[it["id"]] = None
    return out


def run_grid(
    gate: Gate,
    raters: list[Rater],
    attrs: list[Attribute],
    batch_size: int = 10,
    concurrency: int = 6,
    progress=print,
) -> list[dict]:
    """Run every rater over every attribute; returns rating records."""
    jobs = [(r, a) for r in raters for a in attrs]
    records: list[dict] = []
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = {
            ex.submit(rate_attribute, gate, r, a, batch_size): (r, a)
            for r, a in jobs
        }
        done = 0
        for fut in as_completed(futs):
            r, a = futs[fut]
            labels = fut.result()
            n_ok = sum(1 for v in labels.values() if v is not None)
            done += 1
            progress(f"[{done}/{len(jobs)}] {r.name} x {a.key}: {n_ok}/{len(labels)} rated")
            for item_id, label in labels.items():
                records.append({
                    "rater": r.name, "backend": r.backend, "model": r.model,
                    "persona": r.persona, "attr": a.key, "item": item_id,
                    "label": label_to_json(label),
                })
    return records
