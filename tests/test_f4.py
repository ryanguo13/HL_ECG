"""Synthetic waveforms only, sampled at 500 Hz for ten seconds."""

import numpy as np
import pytest

from harness.audit_rules import runtime_guard
from harness.evaluate_policy import _compile, _modules
from policies.candidates.F4 import extension as f4
from policies.seed_v0 import inference as seed
from scripts.build_candidate import sources


def _tone(hz, phase=0.0):
    return np.cos(2 * np.pi * hz * np.arange(5000) / 500 + phase)


def _values(x, **kwargs):
    return dict(zip(f4.EXTRA_NAMES, f4.extra_features(x, **kwargs), strict=True))


def test_same_lead_spectra_and_broadband_correlation_opposite_band_polarities():
    x = np.zeros((12, 5000))
    x[6] = 0.2 * (_tone(3) + _tone(24))
    x[7] = 0.2 * (_tone(3) - _tone(24))
    flipped = x.copy()
    flipped[7] *= -1
    np.testing.assert_array_equal(np.abs(np.fft.rfft(x)), np.abs(np.fft.rfft(flipped)))
    for strip in (x, flipped):
        assert abs(seed.features(strip)[seed.FEATURE_NAMES.index("corr.V1.V2")]) < 1e-12
    a, b = _values(x), _values(flipped)
    assert a["f4.logcov.3Hz.V1.V2"] > 1
    assert a["f4.logcov.24Hz.V1.V2"] < -1
    for hz in (3, 24):
        key = f"f4.logcov.{hz}Hz.V1.V2"
        np.testing.assert_allclose(a[key], -b[key], atol=1e-12)
    for name in a:
        if name.startswith(("f4.s1.", "f4.s2.")):
            np.testing.assert_allclose(a[name], b[name], atol=1e-12)


def test_analytic_millivolt_gain_and_rank_one_matrix_logarithm():
    x = np.zeros((12, 5000))
    x[6:8] = 0.2 * _tone(12)
    z = _values(x)
    # Two identical 0.2 mV cosines give one nonzero covariance eigenvalue
    # equal to twice their variance. All other directions have only the floor.
    diagonal = np.log1p(0.2 ** 2 / 0.010 ** 2) / 2
    np.testing.assert_allclose(z["f4.s1.12Hz.V1"], np.log1p(0.2 / 0.010))
    np.testing.assert_allclose(z["f4.logcov.12Hz.V1.V1"], diagonal)
    np.testing.assert_allclose(z["f4.logcov.12Hz.V1.V2"], diagonal * np.sqrt(2))
    x[7] = 0.2 * _tone(12, np.pi / 2)
    assert abs(_values(x)["f4.logcov.12Hz.V1.V2"]) < 1e-12


def test_second_order_detects_envelope_frequency_and_ignores_mains():
    x = np.zeros((12, 5000))
    x[6] = 0.2 * _tone(24)
    x[7] = x[6] * (1 + 0.6 * _tone(3))
    x[8] = x[6] * (1 + 0.6 * _tone(6))
    z = _values(x)
    assert z["f4.s2.24Hz.3Hz.V1"] < 1e-12
    assert z["f4.s2.24Hz.3Hz.V2"] > 0.45 > z["f4.s2.24Hz.6Hz.V2"]
    assert z["f4.s2.24Hz.6Hz.V3"] > 0.35 > z["f4.s2.24Hz.3Hz.V3"]
    noisy = x + 1.0 + 0.2 * _tone(0.2) + 0.5 * _tone(50) + 0.5 * _tone(60)
    np.testing.assert_allclose(f4.extra_features(noisy), f4.extra_features(x), atol=1e-11)


def test_bad_leads_are_suppressed_before_joint_statistics():
    x = np.zeros((12, 5000))
    np.testing.assert_array_equal(f4.extra_features(x), np.zeros(780))
    x[6] = 0.2 * _tone(12)
    x[7] = 0.01 * _tone(12)
    x[8] = x[6]
    x[8, 404] = np.finfo(np.float64).max
    x[9] = np.clip(x[6], -0.1, 0.1)
    x.flags.writeable = False
    ref = np.zeros_like(x)
    ref[6], ref[9] = x[6], x[9] / 4
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        z = f4.extra_features(x)
    assert z.shape == (780,) and z.dtype == np.float64 and np.isfinite(z).all()
    np.testing.assert_array_equal(z, f4.extra_features(ref, weight=np.ones(12)))
    np.testing.assert_array_equal(f4.extra_features(x, weight=np.zeros(12)), np.zeros_like(z))


def test_joint_policy_uses_seed_gate_and_prunes_only_second_order_under_guard():
    x = np.random.default_rng(24).normal(0, 0.12, (2, 12, 5000)).astype(np.float32)
    x[0, 8] = 0
    x.flags.writeable = False
    w = seed.quality(x[0])["weight"]
    assert np.any((w > 0) & (w < 1))
    full = np.concatenate((seed.features(x[0]), f4.extra_features(x[0], weight=w)))
    assert len(set(f4.EXTRA_NAMES)) == len(f4.EXTRA_NAMES) == 780
    assert all(name.startswith("f4.s2.") for name in f4.EXTRA_NAMES[540:])
    for prune, width in ((False, 780), (True, 540)):
        inference, training = sources("F4", prune)
        with _modules(_compile("inference.py", inference), _compile("training.py", training)) as pkg:
            with runtime_guard():
                names = pkg.inference.FEATURE_NAMES
                batch = pkg.inference.features_batch(x)
                backward = np.stack([pkg.inference.features(row) for row in x[::-1]])
        assert names == seed.FEATURE_NAMES + f4.EXTRA_NAMES[:width]
        assert batch.shape == (2, 294 + width)
        np.testing.assert_array_equal(batch[0], full[:294 + width])
        np.testing.assert_array_equal(batch, backward[::-1])


@pytest.mark.parametrize("x", [np.zeros((5000, 12)), np.zeros((12, 5000), dtype=int),
                               np.full((12, 5000), np.inf), np.full((12, 5000), np.nan)])
def test_reject_invalid_strip(x):
    with pytest.raises(ValueError):
        f4.extra_features(x)


@pytest.mark.parametrize("weight", [np.ones(11), np.full(12, -0.1), np.full(12, np.nan)])
def test_reject_invalid_gate(weight):
    with pytest.raises(ValueError):
        f4.extra_features(np.zeros((12, 5000)), weight=weight)
