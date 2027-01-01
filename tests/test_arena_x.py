"""Test X against both registered feature streams on synthetic 500 Hz strips."""

import numpy as np
import pytest
from scipy.special import expit
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from policies.candidates.X.builder import sources
from scripts.build_candidate import sources as family_sources


def _strip(peaks, terminal=0.):
    u = np.arange(5000) - np.asarray(peaks)[:, None]

    def wave(position, width):
        return np.exp(-0.5 * ((u - position) / width) ** 2).sum(axis=0)

    gain = np.array([.7, 1., .3, -.85, .2, .65, -.6, -.8, .8, 1.2, 1.1, .9])
    x = gain[:, None] * (.11 * wave(-95, 12) - .18 * wave(-12, 4)
                         + wave(0, 6) - .3 * wave(14, 5) + .23 * wave(128, 24))
    x[6:8] += terminal * wave(31, 6)
    return x


@pytest.fixture(scope="module")
def strips():
    regular = _strip(range(200, 4800, 400))
    varied = _strip([205, 610, 1120, 1405, 1810, 2310, 2640, 3100, 3500, 4010, 4390], .6)
    dropout = regular.copy()
    dropout[1] = 0.
    dropout[8, 500] = 15.
    batch = np.stack((regular, varied, dropout, _strip([600, 1200]),
                      np.zeros_like(regular), -regular)).astype(np.float32)
    batch.flags.writeable = False
    return batch


def _package(pair):
    inference, training = pair
    return _modules(_compile("inference.py", inference), _compile("training.py", training))


@pytest.mark.parametrize("prune", [False, True])
def test_exact_parent_and_per_lead_pruning(strips, prune):
    parent = family_sources("F3")
    with _package(parent) as pkg:
        parent_names = pkg.inference.FEATURE_NAMES
        parent_values = pkg.inference.features_batch(strips)
    with _package(family_sources("F2", prune=True)) as pkg:
        beat_names = pkg.inference.FEATURE_NAMES[294:]
        beat_values = pkg.inference.features_batch(strips)[:, 294:]
    assert len(parent_names) == 583 and len(beat_names) == 14 + 12 * 45
    assert beat_values[0, beat_names.index("f2.failed")] == 0
    assert beat_values[1, beat_names.index("f2.cv")] > 0
    assert beat_values[4, beat_names.index("f2.failed")] == 1
    keep = [i for i in range(len(beat_names)) if not prune or i < 14 or (i - 14) % 45 < 33]
    names = parent_names + tuple(beat_names[i] for i in keep)
    expected = np.column_stack((parent_values, beat_values[:, keep]))
    pair = sources(prune)
    assert pair == sources(prune) and pair[1] == parent[1]
    with _package(pair) as pkg:
        mod = pkg.inference
        actual = mod.features_batch(strips)
        reversed_rows = np.stack([mod.features(x) for x in strips[::-1]])
        extra = mod.extra_features(strips[1])
    assert mod.FEATURE_NAMES == names and mod.EXTRA_NAMES == names[294:]
    assert len(set(names)) == len(names) == (993 if prune else 1137)
    assert not any(name.startswith("f2.outlier.") for name in names)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(reversed_rows, expected[::-1])
    np.testing.assert_array_equal(extra, expected[1, 294:])


@pytest.mark.parametrize("prune", [False, True])
def test_joint_fit_and_observe(strips, prune):
    labels = (np.arange(len(strips))[:, None] + np.arange(5)) % 3 == 0
    with threadpool_limits(limits=1, user_api="blas"), _package(sources(prune)) as pkg:
        artifact = pkg.training.fit(strips, labels)
        model = pkg.inference.Predictor(artifact)
        z, scores, checks = model.observe(strips[2])
        expected = pkg.inference.features(strips[2])
        quality = pkg.inference.quality(strips[2])
        probabilities = model.predict_proba(strips[2])
        repeated = model.predict_proba(strips[2])
    assert artifact["coef"].shape == (len(expected), 5)
    assert set(artifact) == {"coef", "bias", "slope", "offset"}
    np.testing.assert_array_equal(z, expected)
    np.testing.assert_allclose(scores, expected @ artifact["coef"] + artifact["bias"], atol=1e-12)
    np.testing.assert_array_equal(probabilities, expit(scores * artifact["slope"] + artifact["offset"]))
    np.testing.assert_array_equal(repeated, probabilities)
    assert checks.keys() == quality.keys()
    for key in quality:
        np.testing.assert_array_equal(checks[key], quality[key])
