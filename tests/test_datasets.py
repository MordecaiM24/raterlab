from pathlib import Path

import pytest

from raterlab.datasets import label_from_json, label_to_json, load_attributes

DATA = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture(scope="module")
def attrs():
    if not DATA.exists():
        pytest.skip("data directory not present")
    return {a.key: a for a in load_attributes(DATA)}


def test_all_attributes_load(attrs):
    assert set(attrs) == {
        "CES.ES", "BCD.PT", "BCD.D", "CN.NES", "CN.NP",
        "EXP.SENT", "FWPE.EMO", "PIS.SENT",
    }


def test_expected_shapes(attrs):
    assert len(attrs["PIS.SENT"].items) == 200
    assert len(attrs["CN.NES"].items) == 60
    assert len(attrs["CES.ES"].human_raters) == 4
    assert len(attrs["BCD.D"].human_raters) == 3


def test_labels_within_domain(attrs):
    for a in attrs.values():
        for it in a.items:
            labels = list(it["human"].values())
            if it["gold"] is not None:
                labels.append(it["gold"])
            for lab in labels:
                if a.level == "multilabel":
                    assert lab <= frozenset(a.domain), (a.key, it["id"], lab)
                else:
                    assert str(lab) in a.domain, (a.key, it["id"], lab)


def test_label_json_roundtrip(attrs):
    for a in attrs.values():
        for it in a.items[:5]:
            for lab in it["human"].values():
                back = label_from_json(label_to_json(lab), a.level)
                assert back == lab
