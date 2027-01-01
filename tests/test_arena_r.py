"""Compare both R designs with the original Y and X on synthetic ECGs."""

import numpy as np
import pytest
from scipy.special import expit
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from policies.candidates.R.builder import sources
from policies.candidates.X.builder import sources as x_sources
from policies.candidates.Y.builder import sources as y_sources


def _package(pair):
    inference, training = pair
    return _modules(_compile("inference.py", inference), _compile("training.py", training))


@pytest.fixture(scope="module")
def strips():
    rng = np.random.default_rng(515)
    x = rng.normal(0, 0.003, (8, 12, 5000))
    for i, row in enumerate(x):
        peaks = np.arange(210, 4700, 375 + 10 * i)
        if i % 2:
            peaks[1::2] += 65
        t = np.arange(5000) - peaks[:, None]
        row += rng.uniform(0.4, 1.2, (12, 1)) * np.exp(-0.5 * (t / 6) ** 2).sum(axis=0)
        row[6:8] -= 0.1 * i * np.exp(-0.5 * ((t - 32) / 7) ** 2).sum(axis=0)
    x[2, 5] = 0
    x[3, 1] += 7.95  # Beat quality depends on amplitude before centering.
    x[6, :, 900:] = 0  # Fewer than three usable beats.
    x[7] = 0
    x = x.astype(np.float32)
    x.flags.writeable = False
    return x


@pytest.mark.parametrize(("prune", "width"), [(False, 554), (True, 14)])
def test_r_keeps_y_then_x_beat_features(strips, prune, width):
    parent = y_sources()
    pair = sources(prune=prune)
    assert pair[1] == parent[1]
    if prune:
        assert b"F2_MORPH" not in pair[0] and b"p_scale" not in pair[0]
    labels = (np.arange(6)[:, None] + np.arange(5)) % 3 == 0
    fit = strips[:len(labels)]
    with threadpool_limits(limits=1, user_api="blas"):
        with _package(parent) as pkg:
            dictionary = pkg.training.fit_dictionary(fit)
            y_names = pkg.inference.FEATURE_NAMES
            y = pkg.inference.features_batch(strips, dictionary)
            quality = [pkg.inference.quality(row) for row in strips]
        with _package(x_sources()) as pkg:
            beat_names = pkg.inference.FEATURE_NAMES[583:]
            beats = pkg.inference.features_batch(strips)[:, 583:]
        with _package(pair) as pkg:
            artifact = pkg.training.fit(fit, labels)
            names = pkg.inference.FEATURE_NAMES
            matrix = pkg.inference.features_batch(strips, artifact)
            model = pkg.inference.Predictor(artifact)
            observations = [model.observe(row) for row in strips]
            probabilities = np.stack([model.predict_proba(row) for row in strips])

    assert len(y_names) == 1351 and len(beat_names) == 554
    assert names == y_names + beat_names[:width]
    assert len(set(names)) == 1351 + width
    assert artifact["coef"].shape == (1351 + width, 5)
    assert beats[1, beat_names.index("f2.cv")] > 0
    assert beats[3, beat_names.index("f2.bad_lead_fraction")] > 0
    np.testing.assert_array_equal(beats[:, 0], [0, 0, 0, 0, 0, 0, 1, 1])
    for key, value in dictionary.items():
        np.testing.assert_array_equal(artifact[key], value)
    np.testing.assert_array_equal(matrix[:, :1351], y)
    np.testing.assert_array_equal(matrix[:, 1351:], beats[:, :width])
    np.testing.assert_array_equal(matrix, [row[0] for row in observations])
    for (_, _, actual), expected in zip(observations, quality, strict=True):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            np.testing.assert_array_equal(actual[key], value)
    scores = np.stack([row[1] for row in observations])
    np.testing.assert_allclose(scores, matrix @ artifact["coef"] + artifact["bias"], atol=1e-12)
    np.testing.assert_array_equal(probabilities, expit(scores * artifact["slope"] + artifact["offset"]))
