"""Synthetic tests for H's QRS phase alignment, path direction and controls."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from harness.evaluate_policy import _compile, _modules
from policies.candidates.next_a import features as a
from policies.candidates.next_c import features as c
from policies.candidates.next_h import features as h
from policies.candidates.T.builder import sources


def _strip(delay=4):
    t = np.arange(500) * 2 - 500
    qrs = np.exp(-.5 * (t / 11) ** 2) - .3 * np.exp(-.5 * ((t - 31) / 8) ** 2)
    x = np.tile(qrs, (12, 10, 1))
    shift = np.arange(10)[:, None] % 4 * 2
    for lead, delta in ((6, 0), (7, delay)):
        x[lead] -= .45 * np.exp(-.5 * ((t + 37 - delta - shift) / 7) ** 2)
    return x.reshape(12, 5000)


def test_identical_phases_across_durations_include_endpoints_only_inside_bounds():
    bounds = np.array([[74, 87], [50, 66], [60, 91], [51, 161]])
    beats = np.full((len(bounds), 12, 161), np.nan)
    first = np.linspace(-.8, .6, 12)
    last = np.linspace(.01, .5, 12)
    for beat, (start, end) in zip(beats, bounds, strict=True):
        beat[:, start:end] = np.linspace(first, last, end - start).T
    v = np.linspace(first, last, 16)
    expected = v / np.sqrt((v ** 2).mean(axis=1, keepdims=True) + .05 ** 2)
    u = h._h_trajectory(beats, bounds)
    assert u.shape == (4, 16, 12) and np.isfinite(u).all()
    for path in u:
        np.testing.assert_allclose(path, expected, atol=2e-15)


def test_weak_amplitude_shrinks_continuously_and_zero_leads_stay_zero():
    beats = np.zeros((3, 12, 16))
    beats[:, 7, :] = np.array([0., 1e-7, .05])[:, None]
    u = h._h_trajectory(beats, np.tile([0, 16], (3, 1)))
    assert not np.delete(u, 7, axis=2).any()
    assert not u[0].any()
    np.testing.assert_allclose(u[1, :, 7], 2e-6, rtol=1e-11)
    np.testing.assert_allclose(u[2, :, 7], 1 / np.sqrt(1 + 1 / 12))


def test_time_reversal_negates_signed_area_and_keeps_stepwise_absolute_area():
    # X -> Y -> X -> Y, then hold Y. Closing the path would add a fourth step.
    u = np.zeros((1, 16, 12))
    u[0, [0, 2], 0] = 1.
    u[0, :, 1] = 1. - u[0, :, 0]
    phase, ranked, loop, absolute = h._h_summary(u)
    reverse, ranks, other, unsigned = h._h_summary(u[:, ::-1])
    np.testing.assert_array_equal(reverse.reshape(16, 12), phase.reshape(16, 12)[::-1])
    np.testing.assert_array_equal(ranked, ranks)
    assert loop[192] == .5 and absolute[192] == 1.5
    assert not loop[193:].any() and not absolute[193:].any()
    np.testing.assert_array_equal(other[192:], -loop[192:])
    np.testing.assert_array_equal(unsigned[192:], absolute[192:])


def test_interpolation_and_all_lead_pairs_match_independent_beatwise_reference():
    beats = np.random.default_rng(42).normal(0, .2, (4, 12, 161))
    bounds = np.array([[61, 91], [58, 101], [40, 87], [69, 91]])
    paths, signed, absolute = [], [], []
    for beat, (start, end) in zip(beats, bounds, strict=True):
        idx = np.linspace(start, end - 1, 16)
        v = np.column_stack([np.interp(idx, np.arange(161), lead) for lead in beat])
        path = v / np.sqrt((v ** 2).mean(axis=1, keepdims=True) + .05 ** 2)
        paths.append(path)
        areas = []
        for i, k in combinations(range(12), 2):
            steps = [p[i] * q[k] - p[k] * q[i] for p, q in zip(path, path[1:])]
            areas.append((sum(steps) / 2, sum(map(abs, steps)) / 2))
        signed.append(np.array(areas)[:, 0])
        absolute.append(np.array(areas)[:, 1])
    u = h._h_trajectory(beats, bounds)
    np.testing.assert_allclose(u, paths, atol=1e-13)
    phase, ranked, loop, unsigned = h._h_summary(u)
    np.testing.assert_allclose(phase, np.median(paths, axis=0).ravel(), atol=1e-13)
    np.testing.assert_allclose(ranked, np.median(np.sort(paths, axis=1), axis=0).ravel(), atol=1e-13)
    assert not np.allclose(ranked, np.sort(phase.reshape(16, 12), axis=0).ravel())
    np.testing.assert_array_equal(loop[:192], phase)
    np.testing.assert_array_equal(unsigned[:192], phase)
    np.testing.assert_allclose(loop[192:], np.median(signed, axis=0), atol=1e-12)
    np.testing.assert_allclose(unsigned[192:], np.median(absolute, axis=0), atol=1e-12)
    for before, after in zip(h._h_summary(u), h._h_summary(u[::-1]), strict=True):
        np.testing.assert_array_equal(before, after)


def test_c_and_h_share_beats_and_bounds_and_mask_rejected_leads(monkeypatch):
    x = _strip()
    x[7] = 50.
    measured = []

    def capture(fun):
        def observe(beats, bounds):
            measured.append((beats.copy(), bounds.copy()))
            return fun(beats, bounds)
        return observe

    monkeypatch.setattr(c, "_c_summarize", capture(c._c_summarize))
    monkeypatch.setattr(h, "_h_trajectory", capture(h._h_trajectory))
    c.features(x)
    phase, ranked, loop, absolute = h.features(x)
    (beats, bounds), (other, other_bounds) = measured
    np.testing.assert_array_equal(beats, other)
    np.testing.assert_array_equal(bounds, other_bounds)
    assert len(beats) and not beats[:, 7].any()
    assert phase.any() and not phase.reshape(16, 12)[:, 7].any()
    assert not ranked.reshape(16, 12)[:, 7].any()
    for i, pair in enumerate(combinations(range(12), 2), start=192):
        if 7 in pair:
            assert loop[i] == absolute[i] == 0.


def test_dc_invariance_invalid_inputs_and_no_usable_beats(monkeypatch):
    x = _strip()
    for before, after in zip(h.features(x), h.features(x + np.linspace(-.4, .4, 12)[:, None]),
                             strict=True):
        np.testing.assert_allclose(before, after, atol=1e-12)
    for wrong in (x.T, x.astype(int), np.full_like(x, np.nan), np.full_like(x, np.inf)):
        with pytest.raises(ValueError):
            h.features(wrong)
    flat = h.features(np.zeros_like(x))
    monkeypatch.setattr(h, "_a_bounds", lambda beats, ok: np.full((len(beats), 2), -1))
    for empty, invalid, width in zip(flat, h.features(x), (192, 192, 258, 258), strict=True):
        np.testing.assert_array_equal(empty, np.zeros(width))
        np.testing.assert_array_equal(invalid, empty)


def test_phase_major_names_and_audited_source_in_both_orders():
    assert h.H_PHASE_NAMES[11:13] == ("h.phase0.V6", "h.phase1.I")
    assert h.H_SORT_NAMES[-1] == "h.rank15.V6"
    assert h.H_LOOP_NAMES[:192] == h.H_ABS_NAMES[:192] == h.H_PHASE_NAMES
    assert h.H_LOOP_NAMES[192] == "h.signed.I_II" and h.H_ABS_NAMES[-1] == "h.absolute.V5_V6"
    parts = [sources()[0]]
    for letter, module in (("a", a), ("c", c), ("h", h)):
        code = Path(module.__file__).read_bytes()
        body = b"\n".join(line for line in code.splitlines()
                          if not line.startswith(b"from policies.candidates.next_a.features import "))
        parts.append(body.replace(b"def features(x):", f"def block_{letter}(x):".encode()))
    records = [_strip().astype(np.float32), np.asfortranarray(_strip(-4))]
    for x in records:
        x.flags.writeable = False
    expected = [h.features(x) for x in records]
    with _modules(_compile("inference.py", b"\n\n".join(parts))) as package:
        for i in (0, 1, 1, 0):
            actual = package.inference.block_h(records[i])
            for row, ref, width in zip(actual, expected[i], (192, 192, 258, 258), strict=True):
                assert row.shape == (width,) and row.dtype == np.float64 and np.isfinite(row).all()
                np.testing.assert_array_equal(row, ref)
