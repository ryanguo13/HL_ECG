"""Synthetic voltage, lead-time and matched-energy checks for AM."""

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from policies.candidates.next_al.features import _al_codes, _al_interpolate, _al_offsets
from policies.candidates.next_am.features import _am_block, _am_position, _am_products
from scripts.next_hl import clock_design as design


@pytest.mark.parametrize("rows", [6, 8])
def test_early_and_late_steps_use_energy_weighted_centroid_and_lead_shrinkage(rows):
    x = np.zeros((5, rows, 12))
    x[:, 1:, 0] = -2.
    x[:, -1, 1] = 1.
    x[:, -1, 2] = 1.e-4
    x[0] = 0.
    x[1] *= 1.e-8
    x[-1] *= -1.
    d, low = _am_position(x)
    assert low == 2
    first = .5/(rows-1)
    e = np.r_[4., 1., 1.e-8, np.zeros(9)]
    c = (4.*first + (1.+1.e-8)*(1.-first))/e.sum()
    expected = e*(np.r_[first, np.full(11, 1.-first)]-c)/(e+e.sum()/144.+1.e-12)
    np.testing.assert_allclose(d, expected, rtol=0., atol=2.e-15)
    assert d[0] < 0 < d[2] < d[1] and not d[3:].any()
    reverse, count = _am_position(x[:, ::-1])
    np.testing.assert_allclose(reverse, -d, rtol=0., atol=2.e-15)
    assert count == low


def test_low_energy_threshold_is_inclusive_and_zeros_enter_median():
    x = np.zeros((5, 6, 12))
    x[:, 1:, 0] = 1.e-6
    x[:2, -1, 1] = 1.e-6
    d, low = _am_position(x)
    assert low == 3 and not d.any()
    x[2, -1, 1] = 1.e-6
    d, low = _am_position(x)
    assert low == 2 and d[0] < 0 < d[1]


def test_position_is_a_median_of_beats_not_a_pooled_energy_centroid():
    rng = np.random.default_rng(404)
    x = rng.normal(size=(6, 8, 12))
    x[0] *= 1.e3
    expected = np.median(np.stack([_am_position(one[None])[0] for one in x]), axis=0)
    np.testing.assert_array_equal(_am_position(x)[0], expected)
    assert np.linalg.norm(expected-_am_position(x[:1])[0]) > .05


@pytest.mark.parametrize("strength", [0., 1.e-12, 1.e-10, 1.001e-10, .35])
def test_one_weak_control_zeroes_all_three_directions_for_this_block(strength):
    voltage = np.zeros((5, 16, 12))
    voltage[:, 0, 0] = 1.
    voltage[:, 1, 6] = strength
    stats = np.empty((3, len(design.STATS)))
    y = _am_block(voltage, (np.r_[-1., np.zeros(11)], 0), stats)
    np.testing.assert_allclose(stats[:, 3], [1., strength, 1.], atol=0., rtol=0.)
    if strength <= 1.e-10:
        assert stats[:, 1].all() and not y.any() and not stats[:, 4:7].any()
    else:
        assert not stats[:, 1].any()
        m = 1./np.sqrt(2.*(1.+1./144.))
        np.testing.assert_allclose(y[:, [0, 18]], [[-m, 0], [0, -m], [m, 0]], rtol=0., atol=1.e-15)
        np.testing.assert_allclose(stats[:, 5], m*m, rtol=0., atol=1.e-15)
        np.testing.assert_allclose(stats[:, 6], m*m*np.array([0., 2., 4.]), atol=1.e-15)


def test_full_signed_morphology_uses_only_opposite_tail_or_head_timing():
    rng = np.random.default_rng(132)
    q = rng.normal(size=(9, 16, 12))
    r = rng.normal(0., .1, (9, 12, 12))
    stats = np.full((3, 2, len(design.STATS)), np.nan)
    y = _am_products(q, r, stats)
    dq, dr = _am_position(q[:, 8:])[0], _am_position(r[:, :6])[0]
    np.testing.assert_array_equal(stats[0, :, 7:], [dr, dq])
    np.testing.assert_array_equal(stats[1, :, 7:], np.roll([dr, dq], 6, axis=1))
    np.testing.assert_array_equal(stats[2, :, 7:], abs(np.stack([dr, dq])))
    u = q/np.sqrt((q*q).sum(axis=2, keepdims=True)+.03)
    z = np.tanh(r/.1)
    v = z/np.sqrt((z*z).sum(axis=2, keepdims=True)+1.)
    for i, (voltage, d, section) in enumerate(((u, dr, slice(192)), (v, dq, slice(192, None)))):
        h = np.median(voltage, axis=0)
        raw = (h*d).ravel()
        expected = raw/np.sqrt(2.*(raw@raw+1./144.))
        np.testing.assert_allclose(y[0, section], expected, rtol=0., atol=1.e-15)
        np.testing.assert_allclose(y[2, section], (h*abs(d)).ravel()/np.linalg.norm(raw)
                                   *np.linalg.norm(expected), rtol=0., atol=1.e-15)
        np.testing.assert_allclose(stats[:, i, 5], expected@expected, rtol=0., atol=1.e-15)
    changed_q, changed_r = q.copy(), r.copy()
    changed_q[:, :8] += 3.
    changed_r[:, 6:] -= 1.
    np.testing.assert_array_equal(_am_products(changed_q, r)[:, 192:], y[:, 192:])
    np.testing.assert_array_equal(_am_products(q, changed_r)[:, :192], y[:, :192])
    np.testing.assert_array_equal(_am_products(-q, -r), -y)


def test_persistent_voltage_survives_even_with_one_flat_time_window():
    q = np.full((7, 16, 12), .4)
    r = np.random.default_rng(844).normal(0., .1, (7, 12, 12))
    stats = np.empty((3, 2, len(design.STATS)))
    y = _am_products(q, r, stats)
    assert y[:, :192].any() and not y[:, 192:].any()
    assert not stats[:, 0, 1:3].any() and np.all(stats[:, 1, 1:3] == [1, 7])
    assert np.all(y[:, :192].reshape(3, 16, 12) == y[:, None, :12])
    for a, b in ((q[:, :-1], r), (q, r[:-1]), (q*np.nan, r), (q, r[:, :, :10])):
        with pytest.raises(ValueError, match="geometry"):
            _am_products(a, b)


@pytest.mark.parametrize("k", [0, 1, 3, 4, 5, 6, 11])
def test_registered_am_codes_preserve_al_prefix_and_slice_exact_deletions(k):
    rng = np.random.default_rng(58)
    x, y = rng.normal(size=(k, 16, 12)), rng.normal(0., .13, (k, 12, 12))
    stats = np.full((3, 2, len(design.STATS)), np.nan)
    with threadpool_limits(1), _modules(_compile("inference.py", design.source("AM"))) as mod:
        inf = mod.inference
        codes = inf._am_codes(x, y, design.NAMES, stats)
        base = _al_codes(x, y, ("AL",))["AL"]
        for name, value in codes.items():
            assert value.shape == (design.width(name),)
            if value.size:
                np.testing.assert_array_equal(value[:336].view(np.uint64), base.view(np.uint64))
            np.testing.assert_array_equal(value, inf._am_codes(x, y, (name,))[name])
        with pytest.raises(ValueError, match="Unknown"):
            inf._am_codes(x, y, ("AMshift",))
        expected = _am_products(*(_al_interpolate(v, _al_offsets(v)) for v in (x, y)))
    np.testing.assert_array_equal(codes["AMq"], codes["AM"][:528])
    np.testing.assert_array_equal(codes["AMr"], np.r_[base, codes["AM"][528:]])
    np.testing.assert_array_equal([codes[name][336:] for name in design.CODES[:3]], expected)
    assert np.all(stats[..., 0] == k)
    if k < 5:
        assert not expected.any() and not stats[..., 2:].any()
        assert np.all(stats[..., 1] == int(k > 0))
        assert bool(base.any()) == bool(k)
    else:
        assert not stats[..., 1].any()
        assert np.linalg.norm(expected-_am_products(x, y)) > 1.e-3
