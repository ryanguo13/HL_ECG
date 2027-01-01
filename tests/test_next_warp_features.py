"""Synthetic phase registration and matched-distance controls for AL."""

import numpy as np
import pytest

from policies.candidates.next_ag.features import _ag_codes
from policies.candidates.next_al.features import (
    _al_codes, _al_interpolate, _al_match, _al_medians, _al_offsets,
)
from scripts.next_hl import warp_design as design


@pytest.mark.parametrize("n", [12, 16])
def test_affine_endpoint_estimate_against_independent_ridge(n):
    rng = np.random.default_rng(207)
    x = rng.normal(size=(10, n, 12))
    x[0] *= 20.  # Force a clipped endpoint as well as interior estimates.
    y = x-x.mean(axis=1, keepdims=True)
    h = np.median(y, axis=0)
    h -= h.mean(0)
    g = np.gradient(h, axis=0)
    design_columns = []
    for t in (np.linspace(1., 0., n), np.linspace(0., 1., n)):
        d = g*t[:, None]
        d -= d.mean(0)
        d -= h*np.sum(d*h)/np.sum(h*h)
        design_columns.append(d.ravel())
    d = np.stack(design_columns, axis=1)
    rho = np.sum(d*d)/144 + 1e-12
    augmented = np.vstack((d, np.eye(2)*np.sqrt(rho)))
    expected = np.stack([np.linalg.lstsq(augmented, np.r_[(v-h).ravel(), 0., 0.], rcond=None)[0] for v in y])
    expected = np.clip(expected-np.median(expected, axis=0), -1., 1.)
    assert (np.abs(expected) == 1).any()
    np.testing.assert_allclose(_al_offsets(x), expected, rtol=0., atol=2e-14)
    np.testing.assert_allclose(_al_offsets(x+rng.normal(size=(10, 1, 12))), expected, rtol=0., atol=2e-14)
    assert not _al_offsets(x[:4]).any()
    assert not _al_offsets(x*1e-12).any()
    assert not _al_offsets(np.repeat(x[:, :1], n, axis=1)).any()


@pytest.mark.parametrize("n", [12, 16])
def test_shared_clock_samples_original_voltage_and_clamps_both_ends(n):
    e = np.array([[1., -1.], [-.3, .6], [-1., -1.], [.5, .5], [0., 0.]])
    x = np.random.default_rng(13).normal(size=(len(e), n, 12))
    actual = _al_interpolate(x, e)
    for i, offsets in enumerate(e):
        at = np.arange(n) - np.linspace(*offsets, n)
        for j in range(12):
            np.testing.assert_allclose(actual[i, :, j], np.interp(at, np.arange(n), x[i, :, j]),
                                       atol=7e-15, rtol=0.)
    np.testing.assert_array_equal(actual[0, [0, -1]], x[0, [0, -1]])
    np.testing.assert_array_equal(actual[-1], x[-1])


def test_perpendicular_reflection_and_changed_direction_with_equal_amplitude():
    base, true, other = np.array([[2., 0., 0.], [-3., 4., 0.], [1., 0., -2.]])
    a, shift, flip, same = _al_match(base, true, other, np.zeros((5, 2)))
    np.testing.assert_allclose(np.stack([a, shift, flip])/np.linalg.norm(same),
                               [[-.6, .8, 0.], [-.6, 0., -.8], [-.6, -.8, 0.]])


@pytest.mark.parametrize("bad", ["same", "registered", "shifted", "parallel", "antiparallel", "short"])
def test_any_degenerate_input_returns_the_whole_block_to_same(bad):
    base, true, other = np.eye(3)
    if bad == "same":
        base *= 1e-12
    elif bad == "registered":
        true *= 1e-10
    elif bad == "shifted":
        other *= 1e-10
    elif bad == "parallel":
        true += 2e10*base
    elif bad == "antiparallel":
        other[:] = -base
    diag = np.empty((3, len(design.STATS)))
    a, shift, flip, same = _al_match(base, true, other, np.zeros((4 if bad == "short" else 5, 2)), diag)
    for x in (a, shift, flip):
        np.testing.assert_array_equal(x, same)
    assert np.all(diag[:, 1] == 1) and not diag[:, 6].any()


@pytest.mark.parametrize("k", [0, 1, 4, 5, 6, 11, 16])
def test_all_arms_match_ag_and_jointly_shift_both_endpoint_pairs(k):
    rng = np.random.default_rng(46)
    x = rng.normal(size=(k, 16, 12))
    y = rng.normal(scale=.08, size=(k, 12, 12))
    stats = np.empty((3, 2, len(design.STATS)))
    out = _al_codes(x, y, design.NAMES, stats)
    u = x/np.sqrt(np.mean(x**2, axis=2, keepdims=True)+.05**2)/np.sqrt(12.)
    ag = _ag_codes(u, np.tanh(y/.1), ("AG",))["AG"]
    np.testing.assert_array_equal(out["ALsame"].view(np.uint64), ag.view(np.uint64))
    np.testing.assert_array_equal(out["AL"], np.r_[out["ALq"], out["ALr"]])
    for arm in design.NAMES:
        assert out[arm].shape == (design.width(arm),)
        np.testing.assert_array_equal(out[arm], _al_codes(x, y, (arm,))[arm])
    valid = np.array([k > 0])
    data = np.stack([out[key] for key in design.CODES])[None]
    design._check(data, valid)
    design._check_stats(stats[None], valid)
    design._check_codes(data, stats[None])
    if k < 5:
        for key in design.CODES:
            np.testing.assert_array_equal(out[key], ag)
        assert not stats[..., 7:].any()
        return
    assert not stats[..., 1].any()
    offsets = _al_offsets(x), _al_offsets(y)
    expected = _al_medians(*(_al_interpolate(z, np.roll(e, -(k//2), axis=0))
                             for z, e in zip((x, y), offsets, strict=True)))
    for j, section in enumerate((slice(192), slice(192, None))):
        baseline = ag[section]/np.linalg.norm(ag[section])
        def orthogonal(v):
            v = v-(v @ baseline)*baseline
            return v/np.linalg.norm(v)
        np.testing.assert_allclose(orthogonal(out["ALshift"][section]), orthogonal(expected[j]), atol=1e-14)
        np.testing.assert_allclose(orthogonal(out["ALflip"][section]), -orthogonal(out["AL"][section]), atol=1e-14)
        np.testing.assert_array_equal(stats[0, j, 2:4], (abs(offsets[j]) == 1).sum(0))
        np.testing.assert_allclose(stats[0, j, 7:9], (offsets[j]**2).sum(0))
        np.testing.assert_allclose(stats[0, j, 9:], abs(offsets[j]).sum(0))


def test_constant_measured_segment_falls_back_independently():
    rng = np.random.default_rng(85)
    q = np.full((9, 16, 12), .25)
    r = rng.normal(scale=.15, size=(9, 12, 12))
    stats = np.empty((3, 2, len(design.STATS)))
    out = _al_codes(q, r, design.NAMES, stats)
    assert not out["ALq"].any() and stats[:, 0, 1].all()
    assert not stats[:, 1, 1].any() and stats[:, 1, 6].min() > 0
    for x, y in ((q[:, :-1], r), (q, r[:8]), (q, r*np.nan)):
        with pytest.raises(ValueError, match="geometry"):
            _al_codes(x, y, design.NAMES)
    with pytest.raises(ValueError, match="Unknown"):
        _al_codes(q, r, ("ALdiag",))
