"""Canonical loading of the six annotation datasets.

Each dataset directory under ``data/`` holds ``codebook.txt`` and ``data.xlsx``.
An *attribute* is one codable dimension of a dataset (e.g. BCD has two:
primary topic and dialogue codes). Attributes carry a measurement level:

- ``nominal``: unordered categories (string labels)
- ``ordinal``: ordered integer scale
- ``multilabel``: sets of category codes (MASI distance)

Human labels come either from multiple annotator columns (``A1``..``An``),
a gold/consensus column, or both.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

Label = object  # str (nominal) | int (ordinal) | frozenset[str] (multilabel)


@dataclass
class Attribute:
    dataset: str
    name: str  # short code, e.g. "ES"
    title: str  # human-readable, e.g. "Emotional support (1-3)"
    level: str  # nominal | ordinal | multilabel
    domain: list[str]  # allowed category codes, as strings
    items: list[dict] = field(default_factory=list)
    # each item: {"id": str, "text": str, "human": {rater: Label}, "gold": Label|None}

    @property
    def key(self) -> str:
        return f"{self.dataset}.{self.name}"

    @property
    def human_raters(self) -> list[str]:
        raters: list[str] = []
        for it in self.items:
            for r in it["human"]:
                if r not in raters:
                    raters.append(r)
        return raters

    def label_matrix(self, raters: list[str]) -> list[list[Label | None]]:
        """Rows = raters, columns = items; None where missing."""
        out = []
        for r in raters:
            out.append([it["human"].get(r) for it in self.items])
        return out


def _parse_label(raw, level: str) -> Label | None:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    if level == "multilabel":
        if isinstance(raw, str):
            vals = ast.literal_eval(raw)
        elif isinstance(raw, (int, float)):
            vals = [int(raw)]
        else:
            vals = list(raw)
        return frozenset(str(int(v)) for v in vals)
    if level == "ordinal":
        return int(raw)
    # nominal: normalize numerics like 3.0 -> "3"
    if isinstance(raw, float) and raw.is_integer():
        return str(int(raw))
    return str(raw).strip()


def parse_label(raw, level: str) -> Label | None:
    """Public wrapper used by the rater-response parser as well."""
    return _parse_label(raw, level)


def label_to_json(label: Label | None):
    if label is None:
        return None
    if isinstance(label, frozenset):
        return sorted(label, key=lambda v: (len(v), v))
    return label


def label_from_json(raw, level: str) -> Label | None:
    if raw is None:
        return None
    if level == "multilabel":
        return frozenset(str(v) for v in raw)
    if level == "ordinal":
        return int(raw)
    return str(raw)


_SPECS = [
    # dataset, attr, title, level, domain, annotator cols pattern, gold col
    ("CES", "ES", "Emotional support (1=low..3=high)", "ordinal", ["1", "2", "3"],
     ["ES(A1)", "ES(A2)", "ES(A3)", "ES(A4)"], None),
    # human data uses 0-9 with 0 = others/not applicable (no 10 observed)
    ("BCD", "PT", "Primary topic of post (0-9)", "nominal",
     [str(i) for i in range(0, 10)], ["PT(A1)", "PT(A2)", "PT(A3)"], None),
    ("BCD", "D", "Dialogue codes (set of 1-7)", "multilabel",
     [str(i) for i in range(1, 8)], ["D(A1)", "D(A2)", "D(A3)"], None),
    ("CN", "NES", "Narrative events (set of 1-5)", "multilabel",
     [str(i) for i in range(1, 6)], ["NES(A1)", "NES(A2)", "NES(A3)"], "NES"),
    ("CN", "NP", "Narrator perspective (1-5)", "nominal",
     [str(i) for i in range(1, 6)], ["NP(A1)", "NP(A2)", "NP(A3)"], "NP"),
    ("EXP", "SENT", "Sentiment (1=neg,2=neutral,3=pos)", "ordinal",
     ["1", "2", "3"], [], "Label"),
    ("FWPE", "EMO", "Discrete emotions (set of 1-12,99)", "multilabel",
     [str(i) for i in list(range(1, 13)) + [99]], [], "E"),
    ("PIS", "SENT", "Sentiment (Negative/Neutral/Positive)", "nominal",
     ["Negative", "Neutral", "Positive"], [], "S"),
]


def load_attributes(data_dir: str | Path) -> list[Attribute]:
    data_dir = Path(data_dir)
    frames: dict[str, pd.DataFrame] = {}
    attrs: list[Attribute] = []
    for ds, name, title, level, domain, ann_cols, gold_col in _SPECS:
        if ds not in frames:
            frames[ds] = pd.read_excel(data_dir / ds / "data.xlsx")
        df = frames[ds]
        attr = Attribute(ds, name, title, level, domain)
        for i, row in df.iterrows():
            text = row["Text"]
            if not isinstance(text, str) or not text.strip():
                continue
            human = {}
            for j, col in enumerate(ann_cols, start=1):
                lab = _parse_label(row[col], level)
                if lab is not None:
                    human[f"A{j}"] = lab
            gold = _parse_label(row[gold_col], level) if gold_col else None
            # keep the item only if at least one human signal exists
            if not human and gold is None:
                continue
            attr.items.append(
                {"id": f"{ds}-{i:03d}", "text": text.strip(), "human": human, "gold": gold}
            )
        attrs.append(attr)
    return attrs


def codebook_text(data_dir: str | Path, dataset: str) -> str:
    return (Path(data_dir) / dataset / "codebook.txt").read_text(errors="replace")
