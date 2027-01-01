"""Independent temporal projection, attenuation, pooling and release checks."""

from copy import deepcopy

import numpy as np
import pytest

from policies.candidates.next_aj.features import _aj_codes
from scripts.next_hl import steady_verify as audit


@pytest.mark.parametrize("n", [12, 16])
def test_constant_measured_segment_has_persistent_signal(n):
    from policies.candidates.next_aj.features import _aj_persistent
    x = np.sin(np.arange(n*12).reshape(1, n, 12)*.13)
    y = np.full((1, 28-n, 12), .25)
    def verify(_, actual, expected):
        np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-13)
    p, flat = audit._project(y, x, verify)
    np.testing.assert_allclose(_aj_persistent(y, x), (p, flat), atol=1e-15)
    assert 0 < np.linalg.norm(p) < np.linalg.norm(flat)


@pytest.mark.parametrize("beats", [0, 1, 2, 6])
def test_independent_projection_and_norm_statistics(beats):
    rng = np.random.default_rng(742)
    t = rng.normal(size=(beats, 16, 12))
    u = t/np.sqrt(np.sum(t*t, axis=2, keepdims=True)+.03)
    r = np.tanh(rng.normal(size=(beats, 12, 12)))
    stats = np.zeros((2, 2, len(audit.STAT_NAMES)))
    observed = _aj_codes(u, r, tuple(audit.WIDTHS), stats)
    expected, errors = audit._reference(u, r, stats)
    assert set(errors) == set(audit.IDENTITIES)
    assert max(errors.values()) < 1e-12
    for name, width in audit.WIDTHS.items():
        assert observed[name].shape == (width,)
        np.testing.assert_allclose(observed[name], expected[name], rtol=0., atol=1e-14)
    if beats:
        stats[1, 1, 1] += 1
        with pytest.raises(ValueError):
            audit._reference(u, r, stats)


def test_near_zero_reference_and_tiny_floor():
    u = np.zeros((2, 16, 12))
    u[:, 1::3, :4] = .2
    r = np.zeros((2, 12, 12))
    r[1, 1::2, :4] = 1e-14
    stats = np.zeros((2, 2, len(audit.STAT_NAMES)))
    observed = _aj_codes(u, r, tuple(audit.WIDTHS), stats)
    expected, errors = audit._reference(u, r, stats)
    assert np.all(stats[:, :, 2] == 2)
    assert max(errors.values()) < 1e-12
    np.testing.assert_allclose(observed["AJ"], expected["AJ"], atol=1e-26)
    # A tiny persistent addition need not change the rounded norm of the whole code.
    assert np.linalg.norm(observed["AJ"]-observed["AJsame"]) > 0
    assert np.all(stats[:, :, 5] < stats[:, :, 3])


def test_energy_ledger_with_known_fallbacks():
    stats = np.zeros((2, 2, 2, len(audit.STAT_NAMES)))
    stats[..., 0] = 5
    stats[..., 3] = 10.
    stats[..., 5] = 10.
    stats[0, 0, 0, [1, 4, 5, 6, 7, 9]] = [2, 3, 8, 2, 1.5, 12]
    table = audit._energy_summary(stats)
    assert table["AJturn"]["Q"]["hits"] == 2
    assert table["AJturn"]["Q"]["strips"] == 1
    assert table["AJturn"]["Q"]["target_fraction"] == .15
    assert table["AJturn"]["Q"]["beats"] == 10
    assert table["AJflat"]["Q"]["hits"] == 0


def test_public_coverage_energy_and_controls():
    data = audit._read("steady_verify")
    audit.check_public(data)
    s = data["summary"]
    assert (s["support"], s["missing"], s["ac_missing"], s["direct"]) == (17054, 18, 26, 160)
    assert s["checked"] == 204 and s["total_checked"] == 204+s["extra_checked"]
    for sides in s["energy"].values():
        for target in sides.values():
            assert target["beats"] == 195714
            assert target["max_gain"] <= 12+audit.TOL
            assert target["max_regular_error"] < audit.TOL
    for field in ("gain_cap", "target", "max_regular_error", "code_delta2", "median_target"):
        changed = deepcopy(data)
        changed["folds"][0]["energy"]["AJturn"]["Q"][field] += 1
        with pytest.raises(ValueError):
            audit.check_public(changed)
    changed = deepcopy(data)
    changed["folds"][0]["errors"]["reverse"] = audit.TOL
    with pytest.raises(ValueError):
        audit.check_public(changed)
