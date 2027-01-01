"""No private data required for the AH geometry identities and release checks."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.next_hl import ah_geometry as audit
from scripts.next_hl.lag_verify import _reference


def _sample(n):
    t = np.arange(n*16*12).reshape(n, 16, 12)
    u = np.sin(.17*t+.0004*t*t)/4
    r = np.cos(.03*t[:, :12]+.00051*t[:, :12]**2)
    ref, _ = _reference(u, r)
    return u, r/np.sqrt(1+np.sum(r*r, axis=2, keepdims=True)), np.stack([ref[k] for k in audit.ARMS])


@pytest.mark.parametrize("n", [1, 2, 5, 6])
def test_replay_two_blocks_against_temporal_dot_products(n):
    u, b, codes = _sample(n)
    for y, x, expected in ((u, b, codes[:, :192]), (b, u, codes[:, 192:])):
        row = audit._block(y, x, expected)
        assert row["errors"].max() < 1e-12
        p, s, a = (row[k] for k in ("projection", "stages", "allocation"))
        np.testing.assert_allclose(p[:, :-1].sum(1), s[0, :3], atol=1e-14)
        np.testing.assert_allclose(s[:, 4:6].mean(1), s[:, -2:].sum(1), atol=1e-14)
        np.testing.assert_allclose(a[:, :, 1].sum(0), s[3, 4:7], atol=1e-14)
        np.testing.assert_allclose(s[1, :3], s[1, 3], atol=1e-14)
        if n <= 2:
            assert abs(a[3, :, 0]).max() < 1e-26
            assert row["center"].max() < 1e-26
        else:
            assert np.all(a[3, :, 0] > 1e-10)
            assert np.all(row["center"] > 1e-10)
        if n == 1:
            assert np.isnan(row["stability"]).all()


def test_forward_and_reverse_have_the_same_loss_and_opposite_turn():
    u, b, _ = _sample(4)
    c = (u-u.mean(1, keepdims=True))/4
    w, d, a, v, _, _ = audit._terms(c, b)
    np.testing.assert_allclose((v[0]+v[1])/2, w-d[0], atol=1e-15)
    np.testing.assert_allclose((v[0]-v[1])/2, a[0], atol=1e-15)
    assert np.max(abs(a[0])) > 1e-6
    assert np.max(abs(audit._energy(v[0])-audit._energy(v[1]))) > 1e-6


def test_parallel_reversal_and_zero_direction():
    step = audit._steps(np.array([[[1., 0.], [2., 0.], [1., 0.]]]))
    np.testing.assert_allclose(step[[0, 1, 7, 9, 10]], 2.)
    np.testing.assert_allclose(step[[2, 3, 8]], 0.)
    step = audit._steps(np.array([[[0., 0.], [1., 0.], [1., 2.]]]))
    np.testing.assert_allclose(step[:4], [5, 0, 4, 1])
    audit._check_steps(step)


def test_duplicate_beats_and_zero_reference():
    u, b, codes = _sample(1)
    row = audit._block(np.repeat(u, 3, axis=0), np.repeat(b, 3, axis=0), codes[:, :192])
    np.testing.assert_allclose(row["stability"], 1.)
    z = audit._block(u, np.zeros_like(b), np.zeros((4, 192)))
    assert not np.any(z["gain"]) and not np.any(z["stages"])
    assert np.all(z["flags"][:, 2] == 1) and not np.any(z["weight"])


def test_reject_changed_code():
    u, b, codes = _sample(3)
    codes[2, 0] += .01
    with pytest.raises(ValueError, match="mismatch"):
        audit._block(u, b, codes[:, :192])


def test_fit_summary_and_changed_ledger():
    report = audit._read("ah_geometry")
    audit.check_public(report)
    for key in ("projection", "steps", "stages", "allocation"):
        bad = deepcopy(report)
        column = bad["folds"][1]["R"][key]
        if key == "allocation":
            column[3][0][1] += .01
        else:
            column[0][0] += .01
        with pytest.raises(ValueError):
            audit.check_public(bad)
