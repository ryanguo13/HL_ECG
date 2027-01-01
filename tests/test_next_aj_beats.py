"""Independent short-matrix checks for the grouped AJ replay."""
import numpy as np
import pytest

from scripts.next_hl import aj_beats as audit
from scripts.next_hl.order_ledger import _read


def test_cross_only():
    z = np.random.default_rng(29).normal(size=(9, 5, 3))
    v = z.reshape(len(z), -1)
    c = np.cov(v.T)
    i, j = np.indices(c.shape)
    mask = (i//3 != j//3) & (i%3 != j%3)
    assert audit._joint(z) == pytest.approx((c[mask]**2).sum()/np.trace(c)**2)
    x = audit._break(z)
    np.testing.assert_array_equal(np.sort(z, 0), np.sort(x, 0))
    assert audit._joint(z) != pytest.approx(audit._joint(x))
    assert audit._joint(np.ones_like(z)) == 0.


@pytest.mark.parametrize("rep", [False, True])
def test_phase_omission_and_constant(rep):
    rng = np.random.default_rng(20)
    u, b = (rng.normal(size=(7, n, 12)) for n in (16, 12))
    y, x = (b, u) if rep else (u, b)
    p, d, flat = audit._phase(y, x, rep)

    def direct(y, x):
        s = y.mean(1)[:, None] @ x.transpose(0, 2, 1)
        v = ((y-y.mean(1, keepdims=True)) @ x.transpose(0, 2, 1))**2
        weights = s*abs(s)/np.sqrt(s*s+v.mean(1, keepdims=True)+1/144)
        return (weights @ x)[:, 0]/x.shape[1]

    np.testing.assert_allclose(p, direct(y, x), atol=1e-14)
    for i in range(12):
        cut = np.delete(b, i, axis=1)
        np.testing.assert_allclose(d[:, i], direct(cut, u) if rep else direct(u, cut), atol=1e-14)
    codes, values = audit._block(y, x, rep)
    shifts = (codes[:3]-codes[3]).reshape(3, y.shape[1], 12)
    assert abs(shifts-shifts[:, :1]).max() < 1e-14
    assert len(values) == len(audit.KEYS)
    assert np.isfinite(values).all()


def test_whole_beat_hull():
    # Three mutually exclusive peaks. The coordinate median is not even in their affine hull.
    x = np.repeat(np.eye(3), 2, axis=0).reshape(6, 1, 3)
    assert audit._geometry(x)[0] == pytest.approx(1/np.sqrt(3))
    assert np.isnan(audit._geometry(x[:4])).all()
    assert audit._geometry(np.ones_like(x)) == [0.]*7


def test_counts_and_matching():
    d = _read("aj_beats")
    assert d["supported"] == 17054 and d["beats"] == 195714 and d["max_error"] < 2e-10
    assert d["high"]["n"] == 5195 and d["low"]["n"] == 11859
    for k, hits in (("Q", 17501), ("R", 19037)):
        a = d["all"]
        assert a[k+"_hit"][1] == hits
        assert a[k+"_mean_W"][1] < a[k+"_energy_W"][1]
        assert a[k+"_turn_actual"][1] < a[k+"_target"][1]
    assert len(d["folds"]) == 5
    for fold in d["folds"]:
        for v in fold.values():
            assert 0 < v["clean"]["n"] <= v["all"]["n"]
            for arm in v.values():
                for f in (*audit.FIELDS, "Q_excess", "R_trim_excess"):
                    assert 0 <= arm[f][2] <= arm["n"]
