"""Synthetic geometry and independent numerical checks of published AO summaries."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.next_hl import ao_wave as w


@pytest.mark.parametrize("trim", [False, True])
def test_gain_common_relative_and_other(trim):
    rng = np.random.default_rng(345)
    p = rng.normal(size=(11, 13, 6))
    g = np.gradient(p, axis=1)
    error = .3*p+g*np.linspace(-1., 2., 6)+rng.normal(size=p.shape)
    x, y, z = (v[:, 1:-1] if trim else v for v in (p, g, error))
    identity = np.eye(6)
    a, b = [(v[..., None]*identity).reshape(-1, 6) for v in (x, y)]
    def loss(m):
        return np.sum((z.ravel()-m@np.linalg.lstsq(m, z.ravel(), rcond=None)[0])**2)/np.sum(z*z)
    c = loss(a)
    d = loss(np.c_[a, y.ravel()])
    e = loss(np.c_[a, b])
    np.testing.assert_allclose(w._timing(p, error, trim), [1-c, c-d, d-e, e], atol=1e-13)


def test_shift_and_gain_do_not_mix():
    x = np.random.default_rng(128).normal(size=(7, 11, 6))
    np.testing.assert_allclose(w._timing(x, x), [1, 0, 0, 0], atol=1e-13)
    assert w._timing(x, np.gradient(x, axis=1))[2] == pytest.approx(0., abs=2e-15)
    assert not w._timing(x, np.zeros_like(x))[:3].any()


def test_same_lead_proportions():
    rng = np.random.default_rng(123)
    p = rng.normal(size=(9, 14, 1))*np.arange(1, 7)
    assert w._shape(p)[0] < 1e-25
    p[:, 4:9, 3] *= -4.
    assert w._shape(p)[0] > .01


def test_span_against_dense_regression():
    rng = np.random.default_rng(871)
    z = rng.normal(size=(12, 12, 12))
    _, p, e, _, _ = w._ao_predict(z)
    d = np.diff(z, axis=1).reshape(-1, 12)
    g = np.gradient(p, axis=1).reshape(-1, 6)
    err = np.zeros(2)
    for target in range(6, 12):
        y = d[:, target]
        x = d[:, [0, 1]+[k for k in range(6, 12) if k != target]]
        for i, design in enumerate((x, np.c_[x, g[:, target-6]])):
            err[i] += np.linalg.lstsq(design, y, rcond=None)[1].item()
    np.testing.assert_allclose(w._span(z, p, e),
                               [err[0]/np.sum(e*e), (err[0]-err[1])/np.sum(e*e),
                                err[0]/np.sum(d[:, 6:]**2)], atol=1e-13)


def test_zero_strip_and_weak_leads():
    _, v = w._segment(np.zeros((5, 16, 12)), .05, .01)
    assert np.isfinite(v).all() and v[w.FIELDS.index("weak")] == 1.
    assert len(v)+3 == len(w.FIELDS)


def test_public_folds_and_energies():
    r = json.loads(Path("arena/next/ao_wave.json").read_bytes())
    assert r["fields"] == list(w.FIELDS)
    assert r["max_abs_error"] < 2e-10
    assert r["all_supported"]["n"] == 17033
    assert sum(k["H01"]["positive"]["n"] for k in r["folds"]) == 227
    for k in r["folds"]:
        assert sum(k["H"+b]["positive"]["n"] for b in ("00","01","10","11")) == k["H"]["positive"]["n"]
        for key in ("S","H"):
            part = k[key]
            assert part["matched"] >= part["used"] > 0
            assert (np.array(part["closer_wrong"])+part["closer_right"] <= part["used"]).all()
    sums = np.asarray(r["signal_sum"]).reshape(2, 4, 8)
    assert (sums[:, :, :4] > 0.).all()
    # Shifting changes the prediction but preserves the target, not its error.
    assert (sums[:, 3, 0] > sums[:, 1, 0]).all()
