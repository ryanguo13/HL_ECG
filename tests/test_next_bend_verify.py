"""Independent transverse matrices, energy diagnostics and released AI checks."""

from copy import deepcopy

import numpy as np
import pytest

from policies.candidates.next_ai.features import _ai_codes
from scripts.next_hl import bend_verify as audit


@pytest.mark.parametrize("n", [12, 16])
def test_explicit_maps_and_transverse_steps(n):
    phase = np.arange(n*12).reshape(1, n, 12)
    x = np.sin(.141*phase + .0032*phase**2)/4
    x[:, 3] = 0.
    x[:, 6] *= 1e-12
    maps = audit._projectors(x[:, 1:-1])
    assert not maps[:, 2].any()
    assert np.linalg.norm(maps[:, 5]) < 1e-20
    matrices, pairs = audit._geometry(x, lambda key, a, b: audit._error(a, b))
    for shifted, (a, b) in enumerate(pairs):
        for i in range(1, n-1):
            p = maps[0, (i-1-shifted*((n-2)//2)) % (n-2)]
            np.testing.assert_allclose(a[0, i-1], (x[0, i]-x[0, i-1]) @ p, atol=1e-15)
            np.testing.assert_allclose(b[0, i-1], (x[0, i+1]-x[0, i]) @ p, atol=1e-15)
    assert np.linalg.norm(matrices[0]-matrices[1]) > 1e-4
    np.testing.assert_allclose(matrices[-1], x.transpose(0, 2, 1) @ x/n -
                               np.diff(x, axis=1).transpose(0, 2, 1) @ np.diff(x, axis=1)/(2*n),
                               atol=1e-15)


@pytest.mark.parametrize("beats", [0, 1, 2, 6])
def test_independent_projection_and_norm_statistics(beats):
    rng = np.random.default_rng(742)
    t = rng.normal(size=(beats, 16, 12))
    u = t/np.sqrt(np.sum(t*t, axis=2, keepdims=True)+.03)
    r = np.tanh(rng.normal(size=(beats, 12, 12)))
    stats = np.zeros((3, 2, len(audit.STAT_NAMES)))
    observed = _ai_codes(u, r, tuple(audit.WIDTHS), stats)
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
    observed = _ai_codes(u, r, tuple(audit.WIDTHS), stats)
    expected, errors = audit._reference(u, r, stats)
    assert np.all(stats[:, :, 2] == 2)
    assert max(errors.values()) < 1e-12
    np.testing.assert_allclose(observed["AI"], expected["AI"], atol=1e-26)
    assert np.linalg.norm(observed["AI"]) < np.linalg.norm(observed["AIsame"])


def test_energy_ledger_with_known_fallbacks():
    stats = np.zeros((2, 3, 2, len(audit.STAT_NAMES)))
    stats[..., 0] = 5
    stats[..., 3] = 10.
    stats[..., 5] = 10.
    stats[0, 0, 0, [1, 4, 5, 6, 7, 9]] = [2, 3, 8, 2, 1.5, 12]
    table = audit._energy_summary(stats)
    assert table["AI"]["Q"]["hits"] == 2
    assert table["AI"]["Q"]["strips"] == 1
    assert table["AI"]["Q"]["target_fraction"] == .15
    assert table["AI"]["Q"]["beats"] == 10
    assert table["AIsym"]["Q"]["hits"] == 0


def test_public_coverage_energy_and_controls():
    data = audit._read("bend_verify")
    audit.check_public(data)
    s = data["summary"]
    assert (s["support"], s["missing"], s["ac_missing"], s["direct"]) == (17054, 18, 26, 160)
    assert s["checked"] == 204 and s["total_checked"] == 204+s["extra_checked"]
    for sides in s["energy"].values():
        for target in sides.values():
            assert target["beats"] == 195714
            assert target["max_gain"] <= 12+audit.TOL
            assert target["max_regular_error"] < audit.TOL
    for field in ("gain_cap", "target", "max_regular_error"):
        changed = deepcopy(data)
        changed["folds"][0]["energy"]["AI"]["Q"][field] += 1
        with pytest.raises(ValueError):
            audit.check_public(changed)
    changed = deepcopy(data)
    changed["folds"][0]["errors"]["reverse"] = audit.TOL
    with pytest.raises(ValueError):
        audit.check_public(changed)
