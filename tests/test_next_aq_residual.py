"""Check the grouped fit residual review without opening raw records."""
import numpy as np
import pytest

from scripts.next_hl import aq_residual as a
from scripts.next_hl.order_ledger import _read


@pytest.mark.parametrize("shape", [(15, 6), (7, 11, 6)])
def test_orthogonal_stack(shape):
    rng = np.random.default_rng(20)
    p, e = rng.normal(size=(2, *shape))
    parts, energy = a._resolve(p, e)
    np.testing.assert_allclose(sum(parts), e, atol=2e-15)
    gram = np.array(parts).reshape(4, -1)
    np.testing.assert_allclose(gram @ gram.T/(e*e).sum(), np.diag(energy), atol=2e-15)
    assert energy.sum() == pytest.approx(1.)
    assert a._resolve(p, 2*p)[1][0] == pytest.approx(1.)
    np.testing.assert_array_equal(a._resolve(p*0, e)[1], [0., 0., 0., 1.])


def test_all_three_required_for_caliper():
    x = np.array([[0.], [.45], [-.45], [.5]])
    t = np.array([[0, 1, 2], [0, 1, 3]])
    u, v = np.array([[1.], [0.]]), np.ones((2, 1))
    checks = a._balanced(x, t, u, v)
    assert checks["0.5"] == dict(n=1, distinct=3, nearer_wrong=[1], nearer_right=[0])
    assert checks["1.0"]["n"] == 2


def test_repeat_without_beat_variation():
    beat = np.random.default_rng(9).normal(size=(12, 12))
    x = np.repeat(beat[None], 10, axis=0)
    _, v = a._strip(x, .001)
    d = dict(zip(a.FIELDS, v, strict=True))
    for k in ("left_cos", "offdiag_cos", "error_cos", "even_odd_ratio"):
        assert d[k] == pytest.approx(1.)
    assert d["median_gap"] < 1e-20


@pytest.mark.parametrize("k,n", [("S", 804), ("H", 676), ("H01", 184)])
def test_counts_and_replay(k, n):
    data = _read("aq_residual")
    assert tuple(data["fields"]) == a.FIELDS
    assert data["supported"]["n"] == 13309 and data["max_abs_error"] < 2e-10
    for b in (0, 1):
        z = [r[k]["strips"][b] for r in data["folds"]]
        assert sum(x["triples"] for x in z) == n
        for x in z:
            assert x["balanced"]["0.5"]["n"] <= x["balanced"]["1.0"]["n"] <= x["triples"]
            for y in x["balanced"].values():
                assert np.all(np.add(y["nearer_wrong"], y["nearer_right"]) <= y["n"])
                assert y["distinct"] <= 3*y["n"]
    if k == "H01":
        assert [r[k]["lost"] for r in data["folds"]] == [138, 202, 124, 226, 219]
