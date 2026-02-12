"""Validation of raterlab.stats against reference implementations.

- nominal/ordinal/interval alpha vs the ``krippendorff`` PyPI package
  (Castro's implementation of Krippendorff 2011), including missing data
- MASI alpha vs ``nltk.metrics.AnnotationTask`` with ``masi_distance``
- a hand-computed toy example (full arithmetic in the comment above TOY)
"""

import math
import random

import pytest

from raterlab.stats import (
    bootstrap_alpha,
    error_decomposition,
    krippendorff_alpha,
    masi_distance,
    pairwise_agreement_matrix,
)

# Hand-computed toy example: 2 observers, 12 units, nominal.
# Pairable units (>=2 ratings): 9. Only unit 6 disagrees (1 vs 2).
# Coincidence n = 18; D_o = 2/18. Marginals: n1=5, n2=7, n3=4, n4=2.
# D_e = (18^2 - (25+49+16+4)) / (18*17) = 230/306.
# alpha = 1 - (2/18)/(230/306) = 1 - 34/230 = 0.8521739...
TOY = [
    [1, 2, 3, 3, 2, 1, 4, 1, 2, None, None, None],
    [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, None, 3],
]


def test_hand_computed_toy_example():
    res = krippendorff_alpha(TOY, "nominal")
    assert res.n_pairable == 9
    assert res.alpha == pytest.approx(1 - 34 / 230, abs=1e-12)


def _random_matrix(rng, n_raters, n_items, values, missing=0.2):
    return [
        [rng.choice(values) if rng.random() > missing else None for _ in range(n_items)]
        for _ in range(n_raters)
    ]


@pytest.mark.parametrize("level", ["nominal", "ordinal", "interval"])
@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_against_reference_package(level, seed):
    krippendorff_ref = pytest.importorskip("krippendorff")
    import numpy as np

    rng = random.Random(seed)
    data = _random_matrix(rng, n_raters=4, n_items=30, values=[1, 2, 3, 4])
    arr = np.array([[v if v is not None else np.nan for v in row] for row in data])
    ref = krippendorff_ref.alpha(reliability_data=arr, level_of_measurement=level)
    got = krippendorff_alpha(data, level).alpha
    assert got == pytest.approx(ref, abs=1e-10)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_masi_alpha_against_nltk_machinery(seed):
    # NLTK's own masi_distance rounds the monotonicity weights (0.67/0.33);
    # we use Passonneau's exact 2/3 and 1/3. Injecting our distance into
    # NLTK's AnnotationTask validates the alpha computation itself.
    nltk_metrics = pytest.importorskip("nltk.metrics")

    rng = random.Random(seed)
    sets = [frozenset(s) for s in ({"1"}, {"2"}, {"1", "2"}, {"2", "3"}, {"1", "2", "3"})]
    data = _random_matrix(rng, n_raters=3, n_items=25, values=sets, missing=0.0)
    triples = [
        (f"c{r}", f"i{u}", data[r][u])
        for r in range(3)
        for u in range(25)
    ]
    task = nltk_metrics.AnnotationTask(data=triples, distance=masi_distance)
    got = krippendorff_alpha(data, "masi").alpha
    assert got == pytest.approx(task.alpha(), abs=1e-10)


def test_masi_distance_values():
    a, b = frozenset({"1", "2"}), frozenset({"1", "2"})
    assert masi_distance(a, b) == 0.0
    assert masi_distance(frozenset({"1"}), frozenset({"1", "2"})) == pytest.approx(1 - (1 / 2) * (2 / 3))
    assert masi_distance(frozenset({"1", "3"}), frozenset({"1", "2"})) == pytest.approx(1 - (1 / 3) * (1 / 3))
    assert masi_distance(frozenset({"1"}), frozenset({"2"})) == 1.0


def test_perfect_and_chance_agreement():
    perfect = [[1, 2, 1, 2, 1, 2], [1, 2, 1, 2, 1, 2]]
    assert krippendorff_alpha(perfect, "nominal").alpha == pytest.approx(1.0)
    rng = random.Random(42)
    noise = _random_matrix(rng, 3, 4000, [1, 2, 3], missing=0.0)
    assert abs(krippendorff_alpha(noise, "nominal").alpha) < 0.05


def test_bootstrap_ci_brackets_point_estimate():
    rng = random.Random(3)
    base = [rng.choice([1, 2, 3]) for _ in range(60)]
    data = [
        [v if rng.random() > 0.15 else rng.choice([1, 2, 3]) for v in base]
        for _ in range(3)
    ]
    res = bootstrap_alpha(data, "nominal", n_boot=500)
    assert res.ci_low is not None
    assert res.ci_low <= res.alpha <= res.ci_high
    assert res.ci_high - res.ci_low < 0.5


def test_error_decomposition():
    gold = [1, 1, 1, 1]
    data = {
        "a": [1, 2, 2, 3],
        "b": [1, 2, 1, 2],
        "c": [1, 2, 1, 1],
    }
    d = error_decomposition(data, gold, "nominal")
    assert d["counts"]["all_correct"] == 1
    assert d["counts"]["systematic"] == 1  # all said 2
    assert d["counts"]["idiosyncratic"] == 1  # one rater wrong
    assert d["counts"]["split"] == 1  # majority wrong, different labels
    assert d["shared_error_rate"] == pytest.approx(1 / 3)


def test_pairwise_agreement():
    data = {"a": [1, 2, 3, None], "b": [1, 2, 1, 2], "c": [1, 1, 1, 1]}
    m = pairwise_agreement_matrix(data, "nominal")
    assert m[("a", "b")] == pytest.approx(2 / 3)
    assert m[("b", "c")] == pytest.approx(2 / 4)


def test_cross_alpha_reduces_to_two_rater_alpha():
    from raterlab.stats import cross_alpha

    rng = random.Random(9)
    a = [[rng.choice([1, 2, 3]) for _ in range(40)]]
    b = [[rng.choice([1, 2, 3]) for _ in range(40)]]
    ref = krippendorff_alpha([a[0], b[0]], "nominal").alpha
    got = cross_alpha(a, b, "nominal", n_boot=0).alpha
    assert got == pytest.approx(ref, abs=1e-12)


def test_cross_alpha_detects_cross_group_disagreement():
    from raterlab.stats import cross_alpha

    # two groups internally consistent but systematically different
    a = [[1, 1, 2, 2] * 10, [1, 1, 2, 2] * 10]
    b = [[2, 2, 1, 1] * 10, [2, 2, 1, 1] * 10]
    res = cross_alpha(a, b, "nominal", n_boot=200)
    assert res.alpha < 0
