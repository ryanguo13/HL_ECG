"""Checks for the descriptive AN split-beat audit."""
import numpy as np
from scripts.next_hl import an_local as a
from scripts.next_hl.order_ledger import _read


def test_known_subspace_and_excluded_limb_leads():
    x = np.zeros((10, 16, 12))
    for i, lead in enumerate([0, 1, 6, 7]):
        x[:, i+1:, lead] = 4 - i
    ref = a._repeat(x)
    assert np.allclose(ref, [1., 1., 0., 1.])
    x[:, :, 2:6] = np.arange(16)[:, None]
    assert np.array_equal(a._repeat(x), ref)
    assert a._repeat(x*0) is None


def test_fixed_positive_same_label_both_sides_and_strict_order():
    r = np.array([[0., 1., -1., -2., 0.], [0., 1., -1., -2., 1.]])
    y = np.array([[1], [0], [1], [0], [0]], bool)
    p = np.arange(5) == 0
    assert list(a._triples(r, p, ~p, y, r.T)) == [(0, 1, 3)]


def test_published_support_and_phase_check():
    for key, counts in (("H", [876, 425, 981]), ("S", [1023, 597, 1126])):
        rows = [r[key] for r in _read("an_local")["folds"]]
        assert [sum(r[k] for r in rows) for k in ("matched", "available", "distinct")] == counts
        for r in rows:
            m = np.array(r["medians"])
            assert m.shape == (3, 10)
            assert (m[:, [1, 5]] > m[:, [2, 6]]).all()
            assert max(r["nearer_error"]) <= r["available"] <= r["matched"]
