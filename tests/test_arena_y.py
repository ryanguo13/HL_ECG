"""Synthetic checks for the standalone F3 + Fisher tournament candidate."""

import numpy as np
import pytest
from scipy.special import expit
from threadpoolctl import threadpool_limits

from harness import evaluate_policy as evaluator
from policies.candidates.Y.builder import sources
from scripts.build_candidate import sources as candidate_sources


def _modules(pair):
    inference, training = pair
    return evaluator._modules(evaluator._compile("inference.py", inference),
                              evaluator._compile("training.py", training))


@pytest.fixture(scope="module")
def strips():
    rng = np.random.default_rng(413)
    t = np.arange(5000) / 500
    phase = t % np.linspace(0.65, 0.95, 10)[:, None, None]
    x = rng.normal(0, 0.003, size=(10, 12, 5000))
    x += rng.normal(size=(10, 12, 1)) * np.exp(-((phase - 0.2) / 0.02) ** 2)
    x += rng.normal(0, 0.2, size=(10, 12, 1)) * np.exp(-((phase - 0.42) / 0.07) ** 2)
    x[1, 7] = 0
    x[3, 6, 20] = 10
    x[5, 8] = np.clip(x[5, 8], -0.01, 0.1)
    x[8, 9] += 7.95  # F3 must see high raw voltage even after seed clipping.
    x[9] = 0
    x = x.astype(np.float32)
    bits = (np.arange(8)[:, None] >> np.arange(3)) & 1
    y = np.column_stack((bits, bits[:, 0] ^ bits[:, 1], bits[:, 1] ^ bits[:, 2]))
    x.flags.writeable = y.flags.writeable = False
    return x, y


@pytest.mark.parametrize("prune", [False, True])
def test_y_matches_both_feature_blocks_and_one_joint_fit(strips, prune):
    x, y = strips
    fit = x[:len(y)]
    pair = sources(prune=prune)
    f1 = candidate_sources("F1", prune=prune)
    assert pair[1] == f1[1]  # unchanged fit-only dictionary, selection and calibration
    with threadpool_limits(limits=1):
        with _modules(candidate_sources("F3")) as pkg:
            parent = pkg.inference.features_batch(x)
            parent_names = pkg.inference.FEATURE_NAMES
            checks = [pkg.inference.quality(row) for row in x]
        with _modules(f1) as pkg:
            dictionary = pkg.training.fit_dictionary(fit)
            fisher = pkg.inference.features_batch(x, dictionary)[:, 294:]
            fisher_names = pkg.inference.FEATURE_NAMES[294:]
        with _modules(pair) as pkg:
            params = evaluator._numeric_arrays(pkg.training.fit(fit, y))
            diag = pkg.training.fit_diagnostics()
            packed = evaluator._pack(params)
            assert evaluator._pack(evaluator._numeric_arrays(pkg.training.fit(fit, y))) == packed
            names = pkg.inference.FEATURE_NAMES
            matrix = pkg.inference.features_batch(x, params)
            model = pkg.inference.Predictor(params)
            observed = [model.observe(row) for row in x]
        code = evaluator._compile("inference.py", pair[0])
        probs, _ = evaluator._predict(code, packed, x)

    width = 583 + (384 if prune else 768)
    assert len(parent_names) == 583 and len(set(names)) == len(names) == width
    assert names == parent_names + fisher_names
    assert params["coef"].shape == (width, 5)
    for key, array in dictionary.items():
        np.testing.assert_array_equal(params[key], array)
    np.testing.assert_array_equal(matrix[:, :583], parent)
    np.testing.assert_array_equal(matrix[:, 583:], fisher)
    np.testing.assert_array_equal(matrix, [row[0] for row in observed])
    for (_, _, actual), expected in zip(observed, checks, strict=True):
        assert actual.keys() == expected.keys()
        for key, array in expected.items():
            np.testing.assert_array_equal(actual[key], array)
    scores = np.stack([row[1] for row in observed])
    np.testing.assert_allclose(scores, matrix @ params["coef"] + params["bias"], atol=1e-12)
    np.testing.assert_array_equal(probs, expit(scores * params["slope"] + params["offset"]))

    # Independently refit the joint dual ridge while holding the dictionary fixed.
    design = matrix[:len(y)]
    reference = []
    for i, row in enumerate(design):
        keep = np.arange(len(y)) != i
        xx, yy = design[keep], y[keep]
        xc = xx - xx.mean(axis=0)
        gram = xc @ xc.T + diag["best_lambda"] * np.eye(len(xx))
        alpha = np.linalg.solve(gram, yy - yy.mean(axis=0))
        reference.append(yy.mean(axis=0) + (row - xx.mean(axis=0)) @ xc.T @ alpha)
    np.testing.assert_allclose(diag["loo_scores"], reference, rtol=1e-9, atol=1e-9)


def test_y_pruning_only_removes_variance_and_renormalizes(strips):
    x, y = strips
    results = []
    for prune in (False, True):
        with threadpool_limits(limits=1), _modules(sources(prune=prune)) as pkg:
            d = pkg.training.fit_dictionary(x[:len(y)])
            results.append((pkg.inference.FEATURE_NAMES, d, pkg.inference.features_batch(x, d)))
    (names, dictionary, full), (kept, refit, pruned) = results
    assert kept == names[:967]
    assert all(name.startswith("fv.mean.") for name in kept[583:])
    assert all(name.startswith("fv.variance.") for name in names[967:])
    assert dictionary.keys() == refit.keys()
    for key, array in dictionary.items():
        np.testing.assert_array_equal(refit[key], array)
    np.testing.assert_array_equal(pruned[:, :583], full[:, :583])
    first = full[:, 583:967]
    np.testing.assert_allclose(pruned[:, 583:], first / np.linalg.norm(first, axis=1, keepdims=True),
                               atol=1e-14)
