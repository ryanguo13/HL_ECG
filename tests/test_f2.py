"""Synthetic 500 Hz strips for the preregistered BeatSync contrast."""

import numpy as np
import pytest

from harness.evaluate_policy import _compile, _modules
from policies.candidates.F2 import extension as f2
from policies.seed_v0 import inference as seed
from scripts.build_candidate import sources


def _strip(peaks=range(200, 4800, 400), wide=(), t_gain=1.0):
    leads = np.array([0.62, 0.95, 0.33, -0.785, 0.145, 0.64, -0.85, -1, 0.7, 1.2, 1.1, 0.8])
    signal = np.zeros(5000)
    for i, r in enumerate(peaks):
        u = np.arange(5000) - r
        w = 2.4 if i in wide else 1
        signal += (0.11 * np.exp(-0.5 * ((u + 92) / 14) ** 2)
                   - 0.22 * np.exp(-0.5 * ((u + 12) / (4 * w)) ** 2)
                   + np.exp(-0.5 * (u / (6 * w)) ** 2)
                   - 0.26 * np.exp(-0.5 * ((u - 14) / (5 * w)) ** 2)
                   + t_gain * 0.26 * np.exp(-0.5 * ((u - 135) / 28) ** 2))
    return leads[:, None] * signal


def _view(x):
    x.flags.writeable = False
    z = f2.extra_features(x)
    assert z.dtype == np.float64 and z.shape == (len(f2.EXTRA_NAMES),)
    assert np.isfinite(z).all()
    return dict(zip(f2.EXTRA_NAMES, z, strict=True))


def test_rate_variability_and_incomplete_boundary_beats():
    stable = _view(_strip())
    assert stable["f2.failed"] == 0
    assert stable["f2.n_peaks_10"] == stable["f2.n_valid_10"] == 1.2
    assert stable["f2.bpm_75"] == 1 and stable["f2.median_rr_s"] == 0.8
    irregular = _view(_strip([200, 800, 1200, 1450, 2000, 2400, 2800, 3200, 3600, 4000, 4400]))
    for statistic in ("rmssd_100ms", "pnn50", "rr_entropy", "cv"):
        assert stable["f2." + statistic] == 0 < irregular["f2." + statistic]
    edge = _view(_strip(range(50, 5000, 410)))
    assert edge["f2.n_peaks_10"] == 1.3
    assert edge["f2.n_valid_10"] == 1.1
    assert edge["f2.median_rr_s"] == pytest.approx(0.82)


def test_phase_alignment_preserves_voltage_and_repolarization_sign():
    x = _strip()
    normal = _view(x)
    shifted = _view(_strip(range(258, 4800, 400)) + np.linspace(-0.6, 0.6, 12)[:, None])
    inverted = _view(_strip(t_gain=-1))
    gain = _view(1.5 * x)
    for lead in f2.F2_LEADS:
        key = f"f2.{lead}.qrs_0ms"
        assert shifted[key] == pytest.approx(normal[key], abs=1e-10)
        assert gain[key] == pytest.approx(1.5 * normal[key], abs=1e-10)
    assert normal["f2.II.p2"] > 0.5
    assert normal["f2.II.t3"] > 0.5 and inverted["f2.II.t3"] < -0.5
    assert normal["f2.V1.t3"] < -0.5
    assert _view(_strip(wide=range(12)))["f2.qrs_100ms"] > normal["f2.qrs_100ms"]


def test_one_wide_complex_survives_equal_power_and_median_aggregation():
    x = _strip()
    y = _strip(wide={3})
    scale = np.sqrt(np.sum(x ** 2) / np.sum(y ** 2))
    y *= scale
    np.testing.assert_allclose(np.sum(y ** 2, axis=1), np.sum(x ** 2, axis=1))
    normal, transient = _view(x), _view(y)
    assert transient["f2.n_valid_10"] == normal["f2.n_valid_10"]
    assert transient["f2.II.r"] == pytest.approx(normal["f2.II.r"] * scale, abs=1e-8)
    assert transient["f2.outlier.rms"] > 0.5 > normal["f2.outlier.rms"]
    assert transient["f2.outlier.II.tail_rms"] > 0.2
    assert transient["f2.outlier.V4.tail_rms"] > 0.2


def test_single_channel_glitch_and_dropout_do_not_create_extra_beats():
    x = _strip()
    x[7, 800:820] += 4
    x[0] = 0
    x[1, 72] = 15
    x[4] = (-1.0) ** np.arange(5000)
    obs = _view(x)
    assert obs["f2.bad_lead_fraction"] == 0.25
    assert obs["f2.n_peaks_10"] == 1.2 and obs["f2.failed"] == 0
    for lead in ("I", "II", "aVL"):
        assert all(val == 0 for key, val in obs.items() if f".{lead}." in key)


@pytest.mark.parametrize("x", [np.zeros((12, 5000)), _strip(peaks=[350, 800]),
                               np.random.default_rng(28).normal(0, 0.02, (12, 5000)),
                               _strip() * (np.arange(12)[:, None] < 2)])
def test_missing_beat_streams_are_explicit_and_neutral(x):
    obs = _view(x)
    assert obs["f2.failed"] == 1
    assert obs["f2.n_valid_10"] < 0.3
    assert all(val == 0 for val in list(obs.values())[4:])


@pytest.mark.parametrize("bad", [np.zeros((5000, 12)), np.zeros((12, 5000), dtype=int),
                                  np.full((12, 5000), np.nan), np.full((12, 5000), np.inf)])
def test_bad_input_rejected(bad):
    with pytest.raises(ValueError):
        f2.extra_features(bad)


@pytest.mark.parametrize("prune", [False, True])
def test_guarded_build_matches_standalone_and_prunes_only_outlier(prune):
    x = np.stack([_strip(), _strip(wide={4}), _strip(t_gain=-1), _strip(peaks=[]),
                  _strip(range(260, 4800, 300))]).astype(np.float32)
    x.flags.writeable = False
    extra = np.stack([f2.extra_features(row) for row in x])
    keep = [not prune or not key.startswith("f2.outlier.") for key in f2.EXTRA_NAMES]
    selected = tuple(key for key, use in zip(f2.EXTRA_NAMES, keep, strict=True) if use)
    expected = np.column_stack((seed.features_batch(x), extra[:, keep]))
    inference, training = sources("F2", prune)
    with _modules(_compile("inference.py", inference), _compile("training.py", training)) as pkg:
        module = pkg.inference
        names = module.FEATURE_NAMES
        z = module.features_batch(x)
        reverse = np.stack([module.features(row) for row in x[::-1]])
    assert names == seed.FEATURE_NAMES + selected
    assert len(set(names)) == len(names) == (848 if prune else 936)
    np.testing.assert_array_equal(z, expected)
    np.testing.assert_array_equal(reverse, z[::-1])
