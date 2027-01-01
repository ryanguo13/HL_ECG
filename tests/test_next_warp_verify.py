"""Independent AL registration, matched controls and grouped-fit coverage checks."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from policies.candidates.next_al import features as policy
from scripts.next_hl import warp_verify as audit


@pytest.mark.parametrize("beats", [0, 1, 2, 4, 5, 6, 13])
def test_voltage_replay_and_diagnostics(beats):
    rng = np.random.default_rng(37)
    q = rng.normal(size=(beats, 16, 12))*.5
    r = rng.normal(size=(beats, 12, 12))*.1
    stats = np.zeros((3, 2, len(audit.STAT_NAMES)))
    with threadpool_limits(1):
        observed = policy._al_codes(q, r, tuple(audit.WIDTHS), stats)
        expected, errors = audit._reference(q, r, stats, policy)
        assert set(errors) == set(audit.IDENTITIES)
        assert max(errors.values()) < 1.e-12
        for name, width in audit.WIDTHS.items():
            assert observed[name].shape == (width,)
            np.testing.assert_allclose(observed[name], expected[name], rtol=0., atol=1.e-12)
        stats[1, 1, 2] += 1.
        with pytest.raises(ValueError, match="replay"):
            audit._reference(q, r, stats, policy)


@pytest.mark.parametrize("n", [12, 16])
def test_affine_error_and_endpoint_extension(n):
    grid = np.arange(n, dtype=float)
    leads = np.arange(1, 13)*.01
    template = np.sin(grid[:, None]*.4)*leads
    g = np.gradient(template, axis=0)
    amplitude = np.array([-6., -.2, 0., .2, 6.])
    beats = template+amplitude[:, None, None]*g
    e, ortho, residual = audit._offsets(beats)
    assert max(ortho, residual) < 1.e-12
    np.testing.assert_allclose(e, policy._al_offsets(beats), rtol=0., atol=1.e-12)
    np.testing.assert_array_equal(e[[0, -1]], [[-1., -1.], [1., 1.]])
    assert np.all(e[1] < 0.) and np.all(e[3] > 0.)
    moved = audit._interpolate(beats, e)
    np.testing.assert_array_equal(moved[0], beats[0, np.minimum(np.arange(n)+1, n-1)])
    np.testing.assert_array_equal(moved[-1], beats[-1, np.maximum(np.arange(n)-1, 0)])
    np.testing.assert_array_equal(moved[2], template)
    np.testing.assert_allclose(moved, policy._al_interpolate(beats, e), rtol=0., atol=1.e-14)


def test_joint_donor_and_group_fallback():
    rng = np.random.default_rng(71)
    q, r = rng.normal(size=(7, 16, 12)), rng.normal(size=(7, 12, 12))*.1
    original, _ = audit._reference(q, r)
    # Jointly reordering beats keeps the template and registration but changes the donor map.
    perm = [1, 0, 3, 2, 4, 6, 5]
    changed, _ = audit._reference(q[perm], r[perm])
    for name in ("AL", "ALflip", "ALsame"):
        np.testing.assert_allclose(original[name], changed[name], rtol=0., atol=1.e-13)
    assert np.linalg.norm(original["ALshift"]-changed["ALshift"]) > .001
    for a, b in ((q[:1].repeat(7, axis=0), r[:1].repeat(7, axis=0)), (np.zeros_like(q), r)):
        stats = np.zeros((3, 2, len(audit.STAT_NAMES)))
        observed = policy._al_codes(a, b, tuple(audit.WIDTHS), stats)
        expected, _ = audit._reference(a, b, stats, policy)
        assert np.all(stats[:, :, 1] == 1)
        for name in audit.ADJUSTED:
            np.testing.assert_array_equal(observed[name], observed["ALsame"])
            np.testing.assert_allclose(observed[name], expected[name], rtol=0., atol=1.e-13)


@pytest.mark.parametrize("reverse", ["estimation", "interpolation"])
def test_reversed_registration_is_rejected_before_pooling(reverse):
    rng = np.random.default_rng(108)
    q = rng.normal(size=(7, 16, 12))*.5
    r = rng.normal(size=(7, 12, 12))*.1
    broken = SimpleNamespace(_al_offsets=policy._al_offsets, _al_interpolate=policy._al_interpolate)
    if reverse == "estimation":
        broken._al_offsets = lambda x: -policy._al_offsets(x)
    else:
        broken._al_interpolate = lambda x, e: policy._al_interpolate(x, -e)
    with pytest.raises(ValueError, match="replay"):
        audit._reference(q, r, inf=broken)


def test_small_or_collinear_directions_fall_back_together():
    e1, e2, e3 = np.eye(3)
    for same, v, w in ((1.e-10*e1, e2, e3), (e1, 1.e-10*e2, e3), (e1, e2, 1.e-10*e3),
                       (e1, e1+1.e-11*e2, e3), (e1, e2, -e1+1.e-11*e3)):
        codes, fallback = audit._matched(same, v, w)
        assert fallback
        for code in codes:
            np.testing.assert_array_equal(code, same)
    matched, fallback = audit._matched(.5*e1, 3*e1+4*e2, 9*e1+2*e3)
    assert not fallback
    np.testing.assert_allclose(matched, [[.3, .4, 0.], [.3, 0., .4], [.3, -.4, 0.]], atol=1.e-15)


def test_selected_merges_short_missing_direct_and_degenerate():
    ids = np.arange(100)
    beats = 5+ids%12
    beats[:4] = [0, 1, 3, 4]
    ac = np.ones(len(ids), dtype=bool)
    ac[[0, 2, 4, 5]] = False
    fallback = np.zeros((len(ids), 2), bool)
    fallback[[4, 5, 6, 8], 0] = True
    fallback[[6, 9], 1] = True
    direct, sample, special = audit._selected(ids, beats, ac, fallback)
    np.testing.assert_array_equal(direct, np.linspace(4, 99, audit.SAMPLE, dtype=int))
    np.testing.assert_array_equal(special, np.r_[0:7, 8, 9])
    np.testing.assert_array_equal(sample, np.union1d(special, direct))
    with pytest.raises(ValueError, match="Insufficient"):
        audit._selected(ids[:35], beats, ac, fallback)


def test_public_coverage_timing_and_distances():
    result = audit._read("warp_verify")
    audit.check_public(result)
    s = result["summary"]
    assert (s["support"], s["missing"], s["short"]) == (17054, 18, 21)
    assert (s["ac_missing"], s["direct"]) == (26, 160)
    assert s["checked"] == 225+s["extra_fallback"]-sum(s[k] for k in (
        "missing_both", "short_ac_missing", "direct_ac_missing"))
    for side in audit.SIDES:
        counts = s["timing"][side]
        assert counts["beats"] == 195714
        assert counts["edge0"] + counts["edge1"] > 0
        for arm in audit.ADJUSTED:
            b = s["energy"][arm][side]
            assert b["beats"] == counts["beats"]
            assert abs(b["actual"]-b["target"]) < audit.TOL
            assert abs(b["delta2"]-s["energy"]["AL"][side]["delta2"]) < audit.TOL
    assert s["max_error"] < audit.TOL


@pytest.mark.parametrize("path", [
    ("short",), ("direct",), ("checked",), ("short_ac_missing",), ("extra_fallback",),
    ("fallback",), ("q_fallback",), ("errors", "direction"), ("errors", "joint_shift"),
    ("errors", "interpolation"), ("errors", "equation"), ("timing", "R", "eligible_beats"),
    ("timing", "Q", "edge0"), ("timing", "R", "abs1"), ("timing", "R", "offset0_sq"),
    ("energy", "AL", "R", "beats"), ("energy", "ALshift", "Q", "max_delta_error"),
    ("energy", "ALflip", "Q", "actual"), ("energy", "AL", "Q", "delta2"),
    ("perturbations", "ALsame", "r_rms_distance"), ("perturbations", "ALflip", "mean_dot"),
])
def test_public_drift_rejected(path):
    changed = deepcopy(audit._read("warp_verify"))
    target = changed["folds"][0]
    for k in path[:-1]:
        target = target[k]
    target[path[-1]] += 1
    with pytest.raises(ValueError):
        audit.check_public(changed)
