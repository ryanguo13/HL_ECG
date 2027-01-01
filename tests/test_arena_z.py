"""Synthetic Round 1 Z checks, using the evaluator's audited in-memory loader."""

import numpy as np
import pytest
from scipy.special import expit
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from policies.candidates.F4 import extension as f4
from policies.candidates.Z.builder import sources
from scripts.build_candidate import sources as family_sources


def _strips():
    t = np.arange(5000) / 500
    phase = (t + 0.5) % 1 - 0.5
    beat = np.exp(-0.5 * (phase / 0.011) ** 2) - 0.4 * np.exp(-0.5 * ((phase - 0.03) / 0.01) ** 2)
    x = np.zeros((5, 12, 5000), dtype=np.float32)
    x[0, 6:] = np.linspace(0.6, 1.1, 6)[:, None] * beat
    # Isolated I violates the limb identities without clipping. Only the seed
    # quality gate sees that discrepancy. V1 has a modulated carrier.
    x[0, 0] = 0.2 * np.cos(2 * np.pi * 3 * t)
    x[0, 6] += 0.1 * np.cos(2 * np.pi * 24 * t) * (1 + 0.6 * np.cos(2 * np.pi * 3 * t))
    x[1] = x[0] * 0.6
    x[1, 0] = 0
    x[2] = -x[0]
    x[2, 6, 100] = 10
    x[3] = np.clip(x[0], -0.08, 0.08)
    # The final row has no usable beats and starts a new feature batch.
    x.flags.writeable = False
    return x


@pytest.mark.parametrize(("prune", "width"), [(False, 780), (True, 540)])
def test_z_preserves_parent_and_weighted_f4_in_order(prune, width):
    x = _strips()
    parent_source, parent_training = family_sources("F3")
    with _modules(_compile("inference.py", parent_source)) as pkg:
        parent = pkg.inference.features_batch(x)
        parent_names = pkg.inference.FEATURE_NAMES
        gate = [pkg.inference.quality(row) for row in x]
    assert len(parent_names) == 583
    assert parent[0, parent_names.index("f3.anchor_missing")] == 0
    assert parent[-1, parent_names.index("f3.anchor_missing")] == 1
    assert 0 < gate[0]["weight"][0] < 1 and gate[2]["weight"][6] == 0
    wavelet = np.stack([f4.extra_features(row, weight=q["weight"]) for row, q in zip(x, gate)])
    i = f4.EXTRA_NAMES.index("f4.s1.3Hz.I")
    assert 0 < wavelet[0, i] < f4.extra_features(x[0])[i]
    assert all(name.startswith("f4.s2.") == (j >= 540) for j, name in enumerate(f4.EXTRA_NAMES))
    assert np.any(wavelet[0, 540:] > 0)

    inference, training = sources(prune)
    assert training == parent_training
    assert (inference, training) == sources(prune)
    with _modules(_compile("inference.py", inference), _compile("training.py", training)) as pkg:
        names = pkg.inference.FEATURE_NAMES
        batch = pkg.inference.features_batch(x)
        singles = np.stack([pkg.inference.features(row) for row in x[::-1]])
    assert names == parent_names + f4.EXTRA_NAMES[:width]
    assert len(set(names)) == 583 + width
    np.testing.assert_array_equal(batch[:, :583], parent)
    np.testing.assert_array_equal(batch[:, 583:], wavelet[:, :width])
    np.testing.assert_array_equal(batch, singles[::-1])


def test_z_observe_and_predictions_use_one_joint_fit():
    x = _strips()
    y = np.eye(5) + np.roll(np.eye(5), 1, axis=1)
    inference, training = sources()
    with threadpool_limits(limits=1, user_api="blas"):
        with _modules(_compile("inference.py", inference), _compile("training.py", training)) as pkg:
            artifact = pkg.training.fit(x, y)
            model = pkg.inference.Predictor(artifact)
            features, scores, checks = model.observe(x[0])
            expected_features = pkg.inference.features_batch(x)[0]
            expected_checks = pkg.inference.quality(x[0])
            probabilities = model.predict_proba(x[0])
            repeat = model.predict_proba(x[0])
        assert artifact["coef"].shape == (1363, 5)
        np.testing.assert_array_equal(features, expected_features)
        np.testing.assert_array_equal(scores, features @ artifact["coef"] + artifact["bias"])
    assert checks.keys() == expected_checks.keys()
    for key in checks:
        np.testing.assert_array_equal(checks[key], expected_checks[key])
    np.testing.assert_array_equal(probabilities, expit(scores * artifact["slope"] + artifact["offset"]))
    np.testing.assert_array_equal(probabilities, repeat)
