"""Synthetic checks for Y with the log-covariance columns of Z."""

import numpy as np
import pytest
from scipy.special import expit
from threadpoolctl import threadpool_limits

from harness.evaluate_policy import _compile, _modules
from policies.candidates.S.builder import sources
from policies.candidates.Y.builder import sources as y_sources
from policies.candidates.Z.builder import sources as z_sources


def _strips():
    t = np.arange(5000) / 500
    phase = t % np.linspace(0.66, 1.03, 6)[:, None, None]
    x = np.exp(-((phase - 0.20) / 0.018) ** 2) * np.linspace(-0.7, 1.3, 12)[:, None]
    x += 0.12 * np.exp(-((phase - 0.47) / 0.055) ** 2)
    x[0, :6] = 0
    x[0, 0] = 0.2 * np.cos(2 * np.pi * 3 * t)  # inconsistent limb lead
    x[1, 7, 100] = 10
    x[2, 8] = np.clip(x[2, 8], -0.05, 0.07)
    x[3, 9] += 0.14 * np.sin(2 * np.pi * 24 * t)
    x[4, 11] += 7.95
    x[5] = 0
    x = x.astype(np.float32)
    x.flags.writeable = False
    return x


@pytest.mark.parametrize(("prune", "added"), [(False, 468), (True, 396)])
def test_s_matches_y_and_only_selected_z_columns(prune, added):
    x = _strips()
    labels = np.eye(5) + np.roll(np.eye(5), 1, axis=1)
    parent, parent_training = y_sources()
    inference, training = sources(prune)
    assert training == parent_training
    assert b"F4_SECOND" not in inference and b"_f4_ifft" not in inference
    with threadpool_limits(limits=1):
        with _modules(_compile("inference.py", parent),
                      _compile("training.py", parent_training)) as pkg:
            dictionary = pkg.training.fit_dictionary(x[:5])
            y_names = pkg.inference.FEATURE_NAMES
            y_matrix = pkg.inference.features_batch(x, dictionary)
            gate = [pkg.inference.quality(row) for row in x]
        with _modules(_compile("inference.py", z_sources()[0])) as pkg:
            z_names = pkg.inference.FEATURE_NAMES
            z_matrix = pkg.inference.features_batch(x)
        with _modules(_compile("inference.py", inference), _compile("training.py", training)) as pkg:
            artifact = pkg.training.fit(x[:5], labels)
            names = pkg.inference.FEATURE_NAMES
            batch = pkg.inference.features_batch(x, artifact)
            model = pkg.inference.Predictor(artifact)
            observed = [model.observe(row) for row in x]
            probabilities = model.predict_proba(x[0])

    assert len(y_names) == 1351
    assert 0 < gate[0]["weight"][0] < 1 and gate[1]["weight"][7] == 0
    assert gate[2]["clipped"][8] and not gate[-1]["weight"].any()
    selected = []
    for i, name in enumerate(z_names):
        if name.startswith("f4.logcov."):
            left, right = name.split(".")[-2:]
            if not prune or left != right:
                selected.append(i)
    assert len(selected) == added
    assert names == y_names + tuple(z_names[i] for i in selected)
    assert len(set(names)) == 1351 + added
    assert artifact["coef"].shape == (1351 + added, 5)
    for key, array in dictionary.items():
        np.testing.assert_array_equal(artifact[key], array)
    np.testing.assert_array_equal(batch[:, :1351], y_matrix)
    np.testing.assert_array_equal(batch[:, 1351:], z_matrix[:, selected])
    np.testing.assert_array_equal(batch, [row[0] for row in observed])
    for (_, _, checks), expected in zip(observed, gate, strict=True):
        assert checks.keys() == expected.keys()
        for key in checks:
            np.testing.assert_array_equal(checks[key], expected[key])
    scores = np.stack([row[1] for row in observed])
    np.testing.assert_allclose(scores, batch @ artifact["coef"] + artifact["bias"], atol=1e-12)
    np.testing.assert_array_equal(probabilities, expit(scores[0] * artifact["slope"] + artifact["offset"]))
