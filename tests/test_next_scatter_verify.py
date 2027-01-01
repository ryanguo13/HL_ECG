"""Independent coordinate-space replay, fallback selection and public AK checks."""

from copy import deepcopy

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from policies.candidates.next_ak.features import _ak_codes
from scripts.next_hl import scatter_verify as audit


@pytest.mark.parametrize("beats", [0, 1, 2, 4, 5, 6, 13])
def test_direct_coordinate_equations_and_statistics(beats):
    rng = np.random.default_rng(742)
    t = rng.normal(size=(beats, 16, 12))
    u = t/np.sqrt(np.sum(t*t, axis=2, keepdims=True)+.03)
    r = np.tanh(rng.normal(size=(beats, 12, 12)))
    stats = np.zeros((3, 2, len(audit.STAT_NAMES)))
    with threadpool_limits(1):
        observed = _ak_codes(u, r, tuple(audit.WIDTHS), stats)
        expected, errors = audit._reference(u, r, stats)
        assert set(errors) == set(audit.IDENTITIES)
        assert max(errors.values()) < 1e-12
        for name, width in audit.WIDTHS.items():
            assert observed[name].shape == (width,)
            np.testing.assert_allclose(observed[name], expected[name], rtol=0., atol=1e-14)
        stats[1, 1, 1] += 1
        with pytest.raises(ValueError):
            audit._reference(u, r, stats)


@pytest.mark.parametrize("n", [5, 8])
def test_stationary_and_zero_scatter(n):
    u = np.tile(np.eye(16, 12)[None], (n, 1, 1))
    r = np.tile(np.eye(12)[None], (n, 1, 1))
    with threadpool_limits(1):
        for x in (u, np.zeros_like(u)):
            expected, errors = audit._reference(x, r)
            observed = _ak_codes(x, r, tuple(audit.WIDTHS))
            for k in audit.ADJUSTED:
                np.testing.assert_allclose(observed[k], observed["AKsame"], atol=1e-15)
                np.testing.assert_allclose(expected[k], observed[k], atol=1e-15)
            assert max(errors.values()) < 1e-12


def test_sample_requires_five_beats_and_deduplicates_ac_fallbacks():
    ids = np.arange(100)
    beats = 5+ids%12
    beats[:4] = [0, 1, 3, 4]
    ac = np.ones(len(ids), dtype=bool)
    ac[[0, 2, 4, 5]] = False
    direct, sample, fallback = audit._selected(ids, beats, ac)
    np.testing.assert_array_equal(direct, np.linspace(4, 99, audit.SAMPLE, dtype=int))
    np.testing.assert_array_equal(fallback, np.arange(6))
    np.testing.assert_array_equal(sample, np.r_[0, 1, 2, 3, 4, 5, direct[1:]])
    with pytest.raises(ValueError, match="Insufficient"):
        audit._selected(ids[:35], beats, ac)


def test_public_coverage_and_energy():
    result = audit._read("scatter_verify")
    audit.check_public(result)
    summary = result["summary"]
    assert (summary["support"], summary["missing"], summary["short"]) == (17054, 18, 21)
    assert (summary["ac_missing"], summary["direct"]) == (26, 160)
    assert summary["checked"] == 225-sum(summary[k] for k in ("missing_both", "short_ac_missing", "direct_ac_missing"))
    for sides in summary["energy"].values():
        for block in sides.values():
            assert block["beats"] == 195714
            assert .5-audit.TOL < block["min_ratio"] <= block["max_ratio"] < 1+audit.TOL
            assert block["max_energy_error"] < audit.TOL
            assert block["marginal_error"] == 0.
    assert summary["max_error"] < audit.TOL


@pytest.mark.parametrize("path", [
    ("short",), ("direct",), ("checked",), ("short_ac_missing",), ("errors", "diagonal"),
    ("energy", "AK", "R", "beats"), ("energy", "AKshift", "Q", "marginal_error"),
    ("energy", "AKdiag", "Q", "actual"), ("energy", "AK", "Q", "min_ratio"),
    ("energy", "AK", "Q", "delta2"), ("perturbations", "AKsame", "r_rms_distance"),
])
def test_public_drift_rejected(path):
    changed = deepcopy(audit._read("scatter_verify"))
    target = changed["folds"][0]
    for k in path[:-1]:
        target = target[k]
    target[path[-1]] += 1
    with pytest.raises(ValueError):
        audit.check_public(changed)
