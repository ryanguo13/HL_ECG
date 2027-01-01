"""Synthetic checks of RR-limited repolarization phases and signed QRS pairing."""

from pathlib import Path

import numpy as np
import pytest

from harness.evaluate_policy import _compile, _modules
from policies.candidates.next_a import features as a
from policies.candidates.next_c import features as c
from policies.candidates.next_h import features as h
from policies.candidates.next_i import features as rep
from policies.candidates.T.builder import sources


def _strip(polarity=1.):
    t = np.arange(5000) * 2 % 1000 - 500
    r = np.exp(-.5 * (t / 11) ** 2) - .3 * np.exp(-.5 * ((t - 31) / 8) ** 2)
    u = .15 * np.exp(-.5 * ((t - 255) / 50) ** 2)
    gain = np.linspace(.5, 1., 12)[:, None]
    gain[6:9] *= -1.
    return gain * r + polarity * u


def test_rr_uses_all_detections_and_fractional_median_before_rounding():
    centers = np.array([200, 330, 579])
    bounds = np.array([[60, 110], [-1, -1], [55, 100]])
    keep, first, last = rep._i_windows(centers, bounds)
    # An unusable next beat still clips the first interval to exactly 30 steps.
    # Final RR = (130 + 249) / 2 = 189.5, floor(0.55 * 189.5) = 104.
    np.testing.assert_array_equal(keep, [True, False, True])
    np.testing.assert_array_equal(first, [240, 609])
    np.testing.assert_array_equal(last, [270, 703])
    bounds[0, 1] += 1
    np.testing.assert_array_equal(rep._i_windows(centers, bounds)[0], [False, False, True])
    bounds[1] = [55, 100]
    _, first, last = rep._i_windows(centers, bounds)
    np.testing.assert_array_equal(first, [360, 609])
    np.testing.assert_array_equal(last, [486, 703])


def test_last_sample_is_inclusive_and_overrun_drops_whole_beat():
    bounds = np.array([[55, 100]])
    keep, first, last = rep._i_windows(np.array([4779]), bounds)
    assert keep[0] and first[0] == 4809 and last[0] == 4999
    signal = np.full((12, 5000), np.nan)
    signal[:, 4809:] = np.linspace(-.2, .3, 191)
    dc = np.linspace(-.05, .05, 12)[None, :]
    actual = rep._i_phase(signal, dc, first, last)
    expected = np.tanh((np.linspace(-.2, .3, 12)[:, None] - dc) / .1)
    np.testing.assert_allclose(actual[0], expected, atol=2e-15)
    keep, first, last = rep._i_windows(np.array([4780]), bounds)
    assert not keep[0] and first.size == last.size == 0


def test_peak_uses_earliest_signed_absolute_maximum_in_half_open_qrs():
    beats = np.zeros((2, 12, 161))
    beats[0, :, [49, 100]] = 2.
    beats[0, 0, [50, 75]] = [-.3, .3]
    beats[0, 1, [75, 99]] = [.2, -.4]
    beats[1, 0, [54, 60, 97]] = [1., .15, -.15]
    actual = rep._i_qrs(beats, np.array([[50, 100], [55, 98]]))
    np.testing.assert_array_equal(actual[:, :2], np.tanh(np.array([[-.3, -.4], [.15, 0]]) / .3))
    assert not actual[:, 2:].any()


def test_controls_isolate_phase_order_and_same_beat_polarity():
    r = np.random.default_rng(50).uniform(-1., 1., size=(3, 12, 12))
    r[:, 0, 0] = [-.8, .3, .7]
    q = np.full((3, 12), .4)
    q[0, 0] = -.4
    wave, ranked, rel, amp = rep._i_summary(r, q)
    np.testing.assert_array_equal(wave, np.median(r, axis=0).ravel())
    np.testing.assert_array_equal(ranked, np.median(np.sort(r, axis=1), axis=0).ravel())
    assert not np.allclose(ranked, np.sort(wave.reshape(12, 12), axis=0).ravel())
    reversed_wave, same_rank, _, _ = rep._i_summary(r[:, ::-1], q)
    np.testing.assert_array_equal(ranked, same_rank)
    assert not np.array_equal(wave, reversed_wave)
    other, other_rank, moved, same_amp = rep._i_summary(r, np.roll(q, 1, axis=0))
    np.testing.assert_array_equal(other, wave)
    np.testing.assert_array_equal(other_rank, ranked)
    np.testing.assert_array_equal(amp, same_amp)
    assert rel[144] == pytest.approx(.28) and moved[144] == pytest.approx(-.12)
    np.testing.assert_array_equal(rel[144:].reshape(12, 12)[:, 1:], moved[144:].reshape(12, 12)[:, 1:])


def test_full_trace_smoothing_local_pedestal_and_products_against_scalar_reference(monkeypatch):
    centers = np.array([300, 571, 1000, 4779])
    bounds = np.array([[56, 109], [61, 101], [58, 95], [62, 100]])
    ok = np.arange(12) != 8
    x = np.random.default_rng(7).normal(0, .12, (12, 5000))
    x[8] = 50.
    monkeypatch.setattr(rep, "_a_detect", lambda signal: (ok, centers))
    padded = np.pad(x, ((0, 0), (1, 1)), mode="symmetric")
    smooth = (padded[:, :-2] + padded[:, 1:-1] + padded[:, 2:]) / 3
    smooth[~ok] = 0.
    beats, phases, peaks = [], [], []
    for center, (lo, hi), delay in zip(centers, bounds, (149, 200, 200, 200), strict=True):
        raw = smooth[:, center - 80:center + 81]
        dc = raw[:, 25:41].mean(axis=1)
        beats.append(raw - dc[:, None])
        segment = beats[-1][:, lo:hi]
        peaks.append([max(lead, key=abs) for lead in segment])
        offset = center - 80 + hi
        grid = np.linspace(offset + 10, offset + delay, 12)
        phases.append(np.column_stack([np.interp(grid, np.arange(5000), lead) for lead in smooth]) - dc)

    def delineate(actual, mask):
        np.testing.assert_array_equal(mask, ok)
        np.testing.assert_allclose(actual, beats, atol=1e-14)
        return bounds

    monkeypatch.setattr(rep, "_a_bounds", delineate)
    r, q = np.tanh(np.array(phases) / .1), np.tanh(np.array(peaks)[:, None, :] / .3)
    wave = np.median(r, axis=0).ravel()
    reference = (wave, np.median(np.sort(r, axis=1), axis=0).ravel(),
                 np.r_[wave, np.median(r*q, axis=0).ravel()],
                 np.r_[wave, np.median(r*np.abs(q), axis=0).ravel()])
    for actual, expected in zip(rep.features(x), reference, strict=True):
        np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_quality_gate_dc_invariance_and_missing_or_invalid_strips(monkeypatch):
    x = _strip()
    wave, _, relative, amplitude = rep.features(x)
    assert wave.max() > .8 and relative[144:].min() < -.7 and amplitude[144:].max() > .7
    for base, moved in zip(rep.features(x), rep.features(x + np.linspace(-.4, .4, 12)[:, None]), strict=True):
        np.testing.assert_allclose(base, moved, atol=1e-12)
    x[7] = 50.
    for row in rep.features(x):
        assert row.any() and not row.reshape(-1, 12)[:, 7].any()
    for wrong in (x[:, 1:], x.astype(int), np.full_like(x, np.nan), np.full_like(x, np.inf)):
        with pytest.raises(ValueError):
            rep.features(wrong)
    flat = rep.features(np.zeros_like(x))
    monkeypatch.setattr(rep, "_a_bounds", lambda beats, ok: np.full((len(beats), 2), -1))
    for empty, invalid, width in zip(flat, rep.features(x), (144, 144, 288, 288), strict=True):
        np.testing.assert_array_equal(empty, np.zeros(width))
        np.testing.assert_array_equal(invalid, empty)


def test_compiled_source_is_deterministic_with_existing_blocks():
    parts = [sources()[0]]
    for letter, module in (("a", a), ("c", c), ("h", h), ("i", rep)):
        code = Path(module.__file__).read_bytes()
        body = b"\n".join(line for line in code.splitlines()
                          if not line.startswith(b"from policies.candidates.next_a.features import "))
        parts.append(body.replace(b"def features(x):", f"def block_{letter}(x):".encode()))
    records = [_strip().astype(np.float32), np.asfortranarray(_strip(-1))]
    for x in records:
        x.flags.writeable = False
    expected = [rep.features(x) for x in records]
    with _modules(_compile("inference.py", b"\n\n".join(parts))) as package:
        for i in (0, 1, 1, 0):
            actual = package.inference.block_i(records[i])
            for row, ref, width in zip(actual, expected[i], (144, 144, 288, 288), strict=True):
                assert row.shape == (width,) and row.dtype == np.float64 and np.isfinite(row).all()
                np.testing.assert_array_equal(row, ref)
