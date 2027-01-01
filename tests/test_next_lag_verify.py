"""Independent path matrices, energy diagnostics and released AH checks."""

from copy import deepcopy

import numpy as np
import pytest

from policies.candidates.next_ah.features import _ah_codes
from scripts.next_hl import lag_verify as audit


@pytest.mark.parametrize("n", [12, 16])
def test_path_orientation_and_jump(n):
    seq, reverse, jump = audit._orders(n)
    a, b, c = (audit._path(order) for order in (seq, reverse, jump))
    np.testing.assert_array_equal(a.T, b)
    np.testing.assert_array_equal(a.sum(1), c.sum(1))
    np.testing.assert_array_equal(a.sum(0), c.sum(0))
    np.testing.assert_array_equal(c.sum(0)+c.sum(1), 2*np.ones(n))
    assert a[-1, 0] == b[0, -1] == c[-1, 0] == 0
    assert c[0, 0] == c[-1, -1] == .5 and c.sum() == n
    assert not np.any((a+b)[c == 1])
    assert c[0, 2] == 1 and c[1, 4] == 1


@pytest.mark.parametrize("beats", [0, 1, 2, 6])
def test_independent_projection_and_norm_statistics(beats):
    rng = np.random.default_rng(742)
    t = rng.normal(size=(beats, 16, 12))
    u = t/np.sqrt(np.sum(t*t, axis=2, keepdims=True)+.03)
    r = np.tanh(rng.normal(size=(beats, 12, 12)))
    stats = np.zeros((3, 2, len(audit.STAT_NAMES)))
    observed = _ah_codes(u, r, tuple(audit.WIDTHS), stats)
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
    stats = np.zeros((3, 2, len(audit.STAT_NAMES)))
    observed = _ah_codes(u, r, tuple(audit.WIDTHS), stats)
    expected, errors = audit._reference(u, r, stats)
    assert np.all(stats[:, :, 2] == 2)
    assert max(errors.values()) < 1e-12
    np.testing.assert_allclose(observed["AH"], expected["AH"], atol=1e-26)
    assert np.linalg.norm(observed["AH"]) < np.linalg.norm(observed["AHsame"])


def test_public_coverage_energy_and_controls():
    data = audit._read("lag_verify")
    audit.check_public(data)
    s = data["summary"]
    assert (s["support"], s["missing"], s["ac_missing"], s["direct"]) == (17054, 18, 26, 160)
    assert s["checked"] == 204 and s["total_checked"] == 204+s["extra_checked"]
    for name, sides in s["energy"].items():
        for k, target in sides.items():
            assert target["beats"] == 195714 and target["tiny"] == 0
            assert target["hits"] == (5 if (name, k) == ("AHjump", "Q") else 0)
            assert target["max_regular_error"] < 3e-16
    capped = s["energy"]["AHjump"]["Q"]
    assert 0 < capped["target_fraction"] < .00006
    assert .33 < capped["target"]-capped["actual"] < .34
    for field in ("gain_cap", "target", "max_regular_error"):
        changed = deepcopy(data)
        changed["folds"][0]["energy"]["AH"]["Q"][field] += 1
        with pytest.raises(ValueError):
            audit.check_public(changed)
    changed = deepcopy(data)
    changed["folds"][0]["errors"]["transpose"] = audit.TOL
    with pytest.raises(ValueError):
        audit.check_public(changed)
