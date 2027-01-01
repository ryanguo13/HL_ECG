"""Independent full-matrix AD reference, controls and publication checks."""

import numpy as np
import pytest

from policies.candidates.next_ad.features import _ad_blocks, _ad_moments
from policies.candidates.next_v.features import _v_smooth
from scripts.next_hl import conditional_verify as verify
from scripts.next_hl.order_ledger import _read


@pytest.mark.parametrize("beats", [5, 9, 24])
def test_full_matrix_reference_and_tiny_components(beats):
    rng = np.random.default_rng(2026)
    n = beats*16
    q = rng.dirichlet(np.ones(24), n)
    q[:, :3] = [0., 1e-297, 1e-25]
    q /= q.sum(1, keepdims=True)
    u = rng.normal(size=(n, 24, 16))
    prior = rng.dirichlet(np.ones(24))
    expected, stats = verify._moments(q, u, prior)
    assert stats["zero"] == 1 and stats["tiny_positive"] == 2
    assert stats["sum_error"] < 1e-13 and stats["center_error"] < 1e-13
    d0, cross = _ad_moments(u, q)
    d = _v_smooth(d0[None], prior).reshape(24, 16)
    d -= d.mean(1, keepdims=True)
    codes = np.r_[d.ravel(), _v_smooth(cross, prior).ravel()/np.sqrt(2.)]
    actual = _ad_blocks(codes[None], tuple(verify.WIDTHS))
    for k in expected:
        np.testing.assert_allclose(actual[k][0], expected[k], atol=2e-14, rtol=0)
    ac = np.column_stack((actual["ADdup"][:, :384], actual["ADdup"][:, 384:960]*np.sqrt(2.)))
    metrics = verify._controls(actual, [0], ac)
    assert metrics["changed"] == 1 and metrics["duplicate_error"] == 0
    with pytest.raises(ValueError, match="reproduce AC"):
        verify._controls(actual, [0], ac+.01)
    actual["ADdup"][0, 960] += .1
    with pytest.raises(ValueError, match="duplicate"):
        verify._controls(actual, [0], ac)


def test_missing_or_invalid_posterior():
    q = np.zeros((80, 24))
    u = np.ones((80, 24, 16))
    prior = np.full(24, 1/24)
    with pytest.raises(ValueError, match="posterior"):
        verify._moments(q, u, prior)
    q[:, 0] = 1.
    blocks, stats = verify._moments(q, u, prior)
    assert stats["zero"] == stats["below_one"] == 23
    np.testing.assert_array_equal(blocks["AD"], blocks["ADshift"])
    assert np.isfinite(blocks["AD"]).all()
    q[0, 1] = -1.
    with pytest.raises(ValueError, match="posterior"):
        verify._moments(q, u, prior)


@pytest.mark.parametrize("field,value", [("changed", 0), ("mean_dot", .3), ("sum_error", 2e-10),
                                         ("duplicate_error", np.nan), ("tiny_positive", 910)])
def test_reject_invalid_summary(field, value):
    rows = [dict(outer=i, direct=32, support=3409+(i==4), missing=5+(i==4),
                 errors=dict.fromkeys(verify.WIDTHS, 0.), changed=3333, rms_distance=.4,
                 mean_dot=.11, sum_error=0., center_error=0., duplicate_error=0.,
                 zero=1, tiny_positive=2, below_one=200) for i in range(5)]
    assert verify.validate(rows)["tiny_positive"] == 10
    rows[0][field] = value
    with pytest.raises(ValueError):
        verify.validate(rows)


def test_published():
    verify.check_public(_read("conditional_verify"))
