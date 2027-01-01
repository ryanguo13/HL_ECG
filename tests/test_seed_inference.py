"""Synthetic 500 Hz strips only. No data-vault or external signal inputs."""

from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

from harness.evaluate_policy import _compile, _modules
from policies.seed_v0 import inference as seed


def _strip(phase=0.0):
    t = np.arange(5000) / 500
    a = 0.3 * np.sin(2 * np.pi * 1.4 * t + phase)
    b = 0.2 * np.cos(2 * np.pi * 2.6 * t + phase)
    chest = [0.4 * np.sin(2 * np.pi * hz * t + phase) for hz in (10, 8, 6, 4, 2, 1)]
    return np.stack([a, b, b - a, -(a + b) / 2, a - b / 2, b - a / 2, *chest])


def _artifact(width):
    return {
        "coef": np.linspace(-0.003, 0.003, width * 5).reshape(width, 5),
        "bias": np.linspace(-0.1, 0.2, 5),
        "slope": np.linspace(0.5, 2.5, 5),
        "offset": np.linspace(0.1, 0.4, 5),
    }


def test_derived_limb_identities_isolate_single_corruption():
    x = _strip()
    good = seed.quality(x)
    np.testing.assert_allclose(good["limb_residual_mv"], 0, atol=1e-14)
    np.testing.assert_array_equal(good["weight"], np.ones(12))
    for lead in range(6):
        broken = x.copy()
        broken[lead] += x[6]
        checks = seed.quality(broken)
        assert 0 < checks["weight"][lead] < 1
        np.testing.assert_allclose(checks["limb_residual_mv"][lead], 0.4 / np.sqrt(2))
        np.testing.assert_array_equal(np.delete(checks["weight"], lead), np.ones(11))
        np.testing.assert_array_equal(checks["limb_residual_mv"][6:], np.zeros(6))


def test_flat_extreme_and_clipped_leads_are_gated_before_prediction():
    x = _strip()
    x[6] = 0.02
    x[7, 100] = -9.0
    x[8] = np.clip(x[8], -0.16, 0.16)
    checks = seed.quality(x)
    for key, index in (("flat", 6), ("extreme", 7), ("clipped", 8)):
        assert checks[key].dtype == np.bool_
        np.testing.assert_array_equal(np.flatnonzero(checks[key]), [index])
    np.testing.assert_array_equal(checks["weight"][6:9], [0, 0, 0.25])
    z = seed.features(x)
    for name, value in zip(seed.FEATURE_NAMES, z):
        if {"V1", "V2"} & set(name.split(".")):
            assert value == 0
    np.testing.assert_array_equal(seed.features(np.zeros_like(x)), np.zeros_like(z))


def test_physical_amplitude_and_one_sided_power():
    x = _strip()
    z = dict(zip(seed.FEATURE_NAMES, seed.features(x), strict=True))
    gain = dict(zip(seed.FEATURE_NAMES, seed.features(x * 2), strict=True))
    np.testing.assert_allclose(z["V1.rms"], 0.4 / (np.sqrt(2) * 0.25))
    np.testing.assert_allclose(gain["V1.rms"], 2 * z["V1.rms"])
    # V1 is 0.4 mV peak at exactly 10 Hz. V2 is on the left edge of [8,12).
    for lead in ("V1", "V2"):
        band = f"{lead}.log_power_8_12Hz"
        np.testing.assert_allclose(np.expm1(z[band]) * 0.01**2, 0.4**2 / 2)
        np.testing.assert_allclose(np.expm1(gain[band]), 4 * np.expm1(z[band]))
        assert z[f"{lead}.log_power_5_8Hz"] < 1e-20
    np.testing.assert_allclose(seed.features(x + 0.5), seed.features(x), atol=1e-12)


def test_bounded_batch_matches_single_across_block_boundary_and_order():
    x = np.stack([_strip(i / 10) for i in range(9)]).astype(np.float32)
    x[1, 10] = 0
    x[4, 0, 4] = 20
    x[6, 2] *= -1
    x.flags.writeable = False
    rows = np.stack([seed.features(record) for record in x])
    assert rows.shape == (9, len(seed.FEATURE_NAMES)) and rows.dtype == np.float64
    assert len(set(seed.FEATURE_NAMES)) == rows.shape[1]
    assert np.isfinite(rows).all()
    np.testing.assert_array_equal(rows, seed.features_batch(x))
    np.testing.assert_array_equal(rows[::-1], seed.features_batch(x[::-1]))
    assert seed.features_batch(x[:0]).shape == (0, rows.shape[1])


def test_observation_and_calibrated_prediction_use_the_same_forward_pass():
    x = _strip().astype(np.float32)
    x.flags.writeable = False
    parameters = _artifact(len(seed.FEATURE_NAMES))
    model = seed.Predictor(parameters)
    observed, scores, checks = model.observe(x)
    z = seed.features(x)
    raw = z @ parameters["coef"] + parameters["bias"]
    expected = expit(raw * parameters["slope"] + parameters["offset"])
    assert scores.shape == expected.shape == (5,)
    np.testing.assert_array_equal(observed, z)
    np.testing.assert_array_equal(scores, raw)
    np.testing.assert_array_equal(model.raw_scores(x), raw)
    np.testing.assert_array_equal(model.predict_proba(x), expected)
    for key, reference in seed.quality(x).items():
        assert checks[key].shape == (12,) and np.isfinite(checks[key]).all()
        np.testing.assert_array_equal(checks[key], reference)


def test_audited_reduction_removes_only_the_66_pair_correlations():
    source = Path(seed.__file__).read_bytes()
    flag = b"INCLUDE_CORRELATIONS = True"
    assert source.count(flag) == 1
    x = _strip()
    x[7] = -x[6]
    x.flags.writeable = False
    full = seed.features(x)
    assert len(seed.FEATURE_NAMES) == len(full) == 294
    assert all(name.startswith("corr.") for name in seed.FEATURE_NAMES[-66:])
    np.testing.assert_allclose(full[seed.FEATURE_NAMES.index("corr.V1.V2")], -1)
    reduced = source.replace(flag, b"INCLUDE_CORRELATIONS = False")
    for content, width in ((source, 294), (reduced, 228)):
        code = _compile("inference.py", content)
        with _modules(code) as package:
            policy = package.inference
            names = policy.FEATURE_NAMES
            z = policy.features(x)
            batch = policy.features_batch(x[None, ...])
            p = policy.Predictor(_artifact(width)).predict_proba(x)
        assert names == seed.FEATURE_NAMES[:width]
        np.testing.assert_array_equal(z, full[:width])
        np.testing.assert_array_equal(batch[0], z)
        assert p.shape == (5,) and np.isfinite(p).all()


@pytest.mark.parametrize("bad", [np.zeros((5000, 12)), np.zeros((12, 5000), dtype=np.int32),
                                  np.full((12, 5000), np.nan)])
def test_invalid_ecg_rejected_in_both_paths(bad):
    with pytest.raises(ValueError):
        seed.features(bad)
    with pytest.raises(ValueError):
        seed.features_batch(bad[None, ...])
