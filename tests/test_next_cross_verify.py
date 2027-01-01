from copy import deepcopy

import numpy as np
import pytest

from scripts.next_hl import cross_verify as cv
from scripts.next_hl.order_ledger import _read
from scripts.next_hl.split import PUBLIC


def test_equal_marginals_opposite_within_tick_direction():
    q = np.zeros((80, 24))
    q[:, 0] = 1.
    u = np.zeros((80, 24, 16))
    u[:, 0, :2] = np.tile([1., -1.], 40)[:, None]
    prior = np.full(24, 1 / 24)
    positive = cv._moments(q, u, prior)
    u[:, 0, 1] *= -1
    negative = cv._moments(q, u, prior)
    assert positive["ACcross"][0] == pytest.approx(1 / np.sqrt(2))
    np.testing.assert_array_equal(positive["ACcross"], -negative["ACcross"])
    for name in ("ACabs", "ACrms", "ACdiag", "ACoff"):
        np.testing.assert_array_equal(positive[name], negative[name])
    with pytest.raises(ValueError):
        cv._moments(q[:-1], u[:-1], prior)


def test_exact_half_beat_and_no_cross_quartet():
    q = np.zeros((80, 24))
    q[:, 3] = 1.
    u = np.zeros((80, 24, 16))
    u[::16, 3, (2, 4)] = 2.
    u[8::16, 3, 3] = -3.
    d = cv._moments(q, u, np.full(24, 1 / 24))
    assert not d["ACcross"].any() and not d["ACabs"][384:].any()
    assert np.flatnonzero(d["ACshift"][384:]).tolist() == [3*24 + 5]
    assert d["ACshift"][384 + 3*24 + 5] < 0 < d["ACrms"][384 + 3*24 + 5]
    assert np.max(np.abs(d["ACdiag"].reshape(24, 16).sum(1))) < 1e-14


def test_controls_are_independent_of_unmodified_diagonal():
    gen = np.random.default_rng(391)
    q = gen.dirichlet(np.ones(24), 96)
    d = cv._moments(q, gen.normal(size=(96, 24, 16)), np.full(24, 1 / 24))
    blocks = {k: v[None] for k, v in d.items()}
    stats = cv._controls(blocks, np.array([0]))
    assert all(r["changed"] == 1 for r in stats.values())
    blocks["ACabs"][0, 3] += .01
    with pytest.raises(ValueError):
        cv._controls(blocks, np.array([0]))


@pytest.mark.skipif(not (PUBLIC / "cross_verify.json").exists(), reason="waveform audit pending")
def test_published_waveform_check():
    data = _read("cross_verify")
    assert data["summary"] == cv.validate(data["folds"])
    for key, value in (("support", 123), ("missing", 60), ("direct", 1)):
        rows = deepcopy(data["folds"])
        rows[2][key] = value
        with pytest.raises(ValueError):
            cv.validate(rows)
    data["folds"][0]["errors"]["AC"] = cv.TOL
    with pytest.raises(ValueError):
        cv.validate(data["folds"])
