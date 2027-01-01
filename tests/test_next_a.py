"""Synthetic controls for A's beatwise and median-template measurements."""

from pathlib import Path

import numpy as np
import pytest

from harness.audit_rules import audit_source
from harness.evaluate_policy import _compile, _modules
from policies.candidates.next_a import features as a
from policies.candidates.T.builder import sources as t_sources


def _strip(*, width=1., tail=0.):
    time = np.arange(5000) * 2 % 1000 - 500

    def pulse(at, sigma):
        return np.exp(-.5 * ((time - at) / sigma) ** 2)

    r = np.array([.8, 1., .3, -.9, .4, .7, .2, .4, .7, 1.2, 1., .8])[:, None]
    s = np.array([.1, .1, .1, -.1, .05, .1, .9, 1., .8, .5, .2, .1])[:, None]
    return (r * pulse(0, 11 * width) - s * pulse(31 * width, 8 * width)
            - .14 * r * pulse(-28 * width, 6 * width) + .12 * r * pulse(-155, 19)
            + .25 * r * pulse(260, 48) + tail * r * pulse(67, 10))


def _named(values):
    return dict(zip(a.A_NAMES, values, strict=True))


def test_standalone_and_appended_inference_are_identical_and_deterministic():
    body = Path(a.__file__).read_bytes()
    audit_source(body, "inference.py")
    assert body.count(b"def features(x):") == 1
    combined = t_sources()[0] + b"\n\n" + body.replace(b"def features(x):", b"def a_features(x):")
    assert len(set(a.A_NAMES)) == 88
    assert len(set(a.A_FULL_NAMES + a.A_CONTROL_NAMES)) == 264
    first = _strip().astype(np.float32)
    first.flags.writeable = False
    second = np.asfortranarray(_strip(tail=.6))
    expected = [a.features(x) for x in (first, second)]
    with _modules(_compile("inference.py", combined)) as package:
        assert len(package.inference.FEATURE_NAMES) == 1895
        for i in (0, 1, 1, 0):
            actual = package.inference.a_features((first, second)[i])
            for value, reference, size in zip(actual, expected[i], (176, 88), strict=True):
                assert value.shape == (size,) and value.dtype == np.float64
                assert np.isfinite(value).all()
                np.testing.assert_array_equal(value, reference)


def test_same_template_and_median_voltages_but_distinct_beat_iqr():
    x = _strip()
    steady, control = a.features(x)
    np.testing.assert_array_equal(steady[:88], control)
    assert not steady[88:].any()
    varying, median_waveform = a.features(x * np.repeat([.75, 1.25] * 5, 500))
    np.testing.assert_allclose(median_waveform, control, atol=1e-12)
    np.testing.assert_allclose(varying[:88], control, atol=1e-12)
    spread = _named(varying[88:])
    assert spread["duration_ms"] == 0.
    assert spread["central_cornell_mv"] == pytest.approx(.5 * _named(control)["central_cornell_mv"])


def test_voltage_gain_and_timing_are_separate():
    x = _strip()
    base = _named(a.features(x)[0][:88])
    high = _named(a.features(2 * x)[0][:88])
    wide = _named(a.features(_strip(width=1.5))[0][:88])
    late = _named(a.features(_strip(tail=.5))[0][:88])
    for key in ("central_cornell_mv", "sokolow_mv", "deepest_plus_v4_mv", "cornell_mv_ms"):
        assert high[key] == pytest.approx(2 * base[key])
    for key in ("duration_ms", "peak_spread_ms", "V1.peak_delay_ms", "V1.terminal_energy_fraction"):
        assert high[key] == pytest.approx(base[key])
    assert wide["duration_ms"] > base["duration_ms"] + 30
    assert wide["peak_spread_ms"] > base["peak_spread_ms"]
    assert late["duration_ms"] > base["duration_ms"] + 30
    assert late["cornell_mv_ms"] > 1.3 * base["cornell_mv_ms"]
    assert late["central_cornell_mv"] == pytest.approx(base["central_cornell_mv"], rel=.01)
    assert late["V1.terminal_energy_fraction"] < base["V1.terminal_energy_fraction"] - .5


def test_exact_windows_units_and_isolation_from_delineation():
    beats = np.zeros((2, 12, 161))
    beats[:, 4, 79] = .8
    beats[:, 8, 85] = -1.2
    beats[:, 8, 103] = -1.6
    beats[:, 9, 80] = -.4
    bounds = np.array([[56, 106], [59, 101]])
    first, second = map(_named, a._a_measure(beats, bounds, np.ones(12, dtype=bool)))
    assert (first["onset_ms"], first["offset_ms"], first["duration_ms"]) == (-48, 52, 100)
    assert first["V3.peak_delay_ms"] == 94
    assert first["V3.terminal_energy_fraction"] == pytest.approx(1.6 ** 2 / (1.2 ** 2 + 1.6 ** 2))
    assert first["cornell_mv_ms"] == pytest.approx(240.)
    assert first["deepest_plus_v4_mv"] == pytest.approx(2.)
    assert second["cornell_mv"] == pytest.approx(2.)
    assert second["V3.terminal_energy_fraction"] == 0.
    for row in (first, second):
        assert row["central_cornell_mv"] == pytest.approx(2.)
        assert row["V3.central_span_fraction"] == pytest.approx(.75)
        assert row["V4.central_span_fraction"] == pytest.approx(.25)


def test_template_remeasured_after_waveform_cancellation_and_one_beat_fallback():
    x = _strip()
    opposite, control = a.features(x * np.repeat([-1., 1.] * 5, 500))
    assert _named(opposite[:88])["duration_ms"] > 0
    assert not control.any()
    single, control = a.features(x * np.repeat([0] * 4 + [1] + [0] * 5, 500))
    assert control.any()
    np.testing.assert_array_equal(single[:88], control)
    assert not single[88:].any()


def test_dc_rejection_and_no_partial_voltage_formula_when_lead_missing():
    x = _strip()
    y = x + np.linspace(-.5, .5, 12)[:, None]
    for before, after in zip(a.features(x), a.features(y), strict=True):
        np.testing.assert_allclose(before, after, atol=1e-12)
    x[8] = 0.
    x[9] = 50.
    x[10] = np.where(np.arange(5000) % 2, -1., 1.)
    row = _named(a.features(x)[0][:88])
    assert row["sokolow_mv"] > 1.
    assert row["deepest_plus_v4_mv"] == row["cornell_mv"] == row["central_cornell_mv"] == 0.
    assert all(v == 0. for k, v in row.items() if k.startswith(("V3.", "V4.", "V5.")))


def test_missing_multilead_signal_and_invalid_inputs():
    flat = np.zeros((12, 5000))
    lone = flat.copy()
    lone[0] = _strip()[0]
    spike = flat.copy()
    spike[:, 2500] = 1.
    for x in (flat, lone, spike):
        full, control = a.features(x)
        assert full.shape == (176,) and control.shape == (88,)
        assert not full.any() and not control.any()
    for x in (flat[:, :-1], flat.astype(int), np.full_like(flat, np.nan), np.full_like(flat, np.inf)):
        with pytest.raises(ValueError):
            a.features(x)
