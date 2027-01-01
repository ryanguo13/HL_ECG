"""Synthetic tests for U's phase-specific reuse of Y's Fisher dictionary."""

import numpy as np
import pytest
from scipy.special import expit
from threadpoolctl import threadpool_limits

from harness import evaluate_policy as evaluator
from policies.candidates.U.builder import sources
from policies.candidates.Y.builder import sources as parent_sources


def _modules(pair):
    return evaluator._modules(evaluator._compile("inference.py", pair[0]),
                              evaluator._compile("training.py", pair[1]))


@pytest.fixture(scope="module")
def strips():
    rng = np.random.default_rng(407)
    x = rng.normal(0, .002, size=(9, 12, 5000))
    phase = np.arange(5000) % np.arange(300, 480, 20)[:, None, None]
    x += rng.normal(size=(9, 12, 1)) * np.exp(-((phase - 100) / 10) ** 2)
    x += rng.normal(0, .2, size=(9, 12, 1)) * np.exp(-((phase - 215) / 28) ** 2)
    x[2, 8] = 0
    x[4, 9] += 7.95
    x[-1] = 0
    bits = np.arange(8)[:, None] >> np.arange(3) & 1
    y = np.column_stack((bits, bits[:, 0] ^ bits[:, 2], bits[:, 1] ^ bits[:, 2]))
    x = x.astype(np.float32)
    x.flags.writeable = y.flags.writeable = False
    return x, y


def test_u_phase_ownership_and_empty_window(strips):
    x, y = strips
    with threadpool_limits(limits=1), _modules(sources()) as pkg:
        policy = pkg.inference
        c = policy.CENTERS
        qrs, repol = policy._phase_masks(np.array([200, 360, 900]))
        assert not (qrs & repol).any()
        np.testing.assert_array_equal(c[qrs], np.r_[160:250:5, 320:410:5, 860:950:5])
        np.testing.assert_array_equal(c[repol], np.r_[250:320:5, 410:560:5, 950:1100:5])

        # A synthetic anchor at the last descriptor leaves just the second window empty.
        d = pkg.training.fit_dictionary(x[:len(y)])
        patches = policy.sample_descriptors(x[0], c)
        code = policy.fisher(patches, d, c[-1:])
        assert code[-386] == 0.
        np.testing.assert_array_equal(code[-385:], np.r_[np.zeros(384), 1.])


def _reference_blocks(parent, strip, dictionary):
    # Independently select every center and sum explicit standardized residuals.
    _, anchors, _ = parent._f3_anchors(strip.astype(np.float64))
    assert anchors is not None and np.diff(anchors).min() >= 240
    c = parent.CENTERS
    delta = c[:, None] - anchors
    z = parent.whiten(parent.sample_descriptors(strip, c),
                      dictionary["pca_mean"], dictionary["pca_whitening"])
    priors = dictionary["gmm_priors"]
    means, variances = dictionary["gmm_means"], dictionary["gmm_vars"]
    q = parent.posterior(z, priors, means, variances)
    result = []
    for start, end in ((-40, 50), (50, 200)):
        use = np.any((delta >= start) & (delta < end), axis=1)
        residual = (z[use, None, :] - means) / np.sqrt(variances)
        u = (q[use, :, None] * residual).mean(axis=0) / np.sqrt(priors[:, None])
        code = (np.sign(u) * np.sqrt(np.abs(u))).ravel()
        result.append(np.r_[code / np.linalg.norm(code), 0.])
    return np.concatenate(result)


def test_u_joint_fit_parent_prefix_and_pruning(strips):
    x, y = strips
    fit = x[:len(y)]
    parent = parent_sources()
    with threadpool_limits(limits=1), _modules(parent) as pkg:
        d = pkg.training.fit_dictionary(fit)
        base = pkg.inference.features_batch(x, d)
        names = pkg.inference.FEATURE_NAMES
        ref = _reference_blocks(pkg.inference, x[0], d)
    assert len(names) == 1351
    for prune in (False, True):
        pair = sources(prune)
        assert pair[1] == parent[1]
        with threadpool_limits(limits=1), _modules(pair) as pkg:
            params = pkg.training.fit(fit, y)
            matrix = pkg.inference.features_batch(x, params)
            model = pkg.inference.Predictor(params)
            observed = [model.observe(row) for row in x]
            probs = [model.predict_proba(row) for row in x]
            actual_names = pkg.inference.FEATURE_NAMES
        width = 1736 if prune else 2121
        assert params["coef"].shape == (width, 5)
        assert len(set(actual_names)) == len(actual_names) == width
        assert actual_names[:1351] == names
        assert actual_names[1351:] == tuple(
            f"u.{phase}.{field}" for phase in (("qrs",) if prune else ("qrs", "repol"))
            for field in names[583:967] + ("missing",)
        )
        for key, array in d.items():
            np.testing.assert_array_equal(params[key], array)
        np.testing.assert_array_equal(matrix[:, :1351], base)
        np.testing.assert_array_equal(matrix, [row[0] for row in observed])
        scores = np.stack([row[1] for row in observed])
        np.testing.assert_allclose(scores, matrix @ params["coef"] + params["bias"], atol=1e-12)
        np.testing.assert_array_equal(probs, expit(scores * params["slope"] + params["offset"]))
        np.testing.assert_allclose(matrix[0, 1351:], ref[:width - 1351], atol=1e-10)
        missing = np.r_[np.zeros(384), 1.]
        np.testing.assert_array_equal(matrix[-1, 1351:], np.tile(missing, 1 if prune else 2))
        if not prune:
            full = matrix
        else:
            np.testing.assert_array_equal(matrix, full[:, :width])
