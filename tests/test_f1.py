"""Synthetic F1 checks through the same source and runtime guards as deployment."""

import numpy as np
import pytest
from scipy.special import expit, softmax
from threadpoolctl import threadpool_limits

from harness import evaluate_policy as evaluator
from policies.candidates.F1.builder import sources
from policies.seed_v0 import inference as seed


def _codes(prune=False):
    source, training = sources(prune=prune)
    return evaluator._compile("inference.py", source), evaluator._compile("training.py", training)


@pytest.fixture(scope="module")
def strips():
    rng = np.random.default_rng(401)
    x = rng.normal(0, 0.025, size=(12, 12, 5000))
    t = np.arange(5000) / 500
    x += rng.normal(size=(12, 12, 1)) * np.exp(-((t % 0.82 - 0.25) / 0.022)**2)
    a, b = x[:, 0], x[:, 1]
    x[:, 2:6] = np.stack([b - a, -(a + b) / 2, a - b / 2, b - a / 2], axis=1)
    x[1, 6] = 0
    x[3, 8, 300] = 10
    x[5, 9] = np.clip(x[5, 9], -0.025, 0.025)
    x = x.astype(np.float32)
    y = np.tile([[1, 0, 0, 0, 0], [0, 1, 1, 1, 1]], (6, 1))
    x.flags.writeable = y.flags.writeable = False
    return x, y


def test_window_geometry_whitening_and_fit_sampling_limit(strips):
    x, _ = strips
    code, train = _codes()
    with threadpool_limits(limits=1), evaluator._modules(code, train) as pkg:
        inf = pkg.inference
        centers = inf.CENTERS
        patches = inf.sample_descriptors(x[1], centers)
        sample = pkg.training._sample_patches(x)
        mean, transform = pkg.training._pca(sample)
        # A virtual repeated array exercises the 512-record cap without
        # allocating the raw split or keeping all its descriptors.
        repeated = np.broadcast_to(x[0], (513, 12, 5000))
        capped_shape = pkg.training._sample_patches(repeated).shape
    assert capped_shape == (512 * 128, 91)
    assert patches.shape == (980, 91)
    assert sample.shape == (len(x) * 128, 91)
    np.testing.assert_array_equal(patches.reshape(980, 7, 13)[:, :, 6], 0)
    center = centers[300]
    times = center + np.array([0, -3, 3, -12, 12, -48, 48])
    values = x[1].astype(float)
    volts = np.stack([values[:, t] - values[:, t-250:t+251].mean(axis=1) for t in times])
    volts *= seed.quality(x[1])["weight"]
    field = np.column_stack((volts, volts.std(axis=1)))
    field[1:] -= field[0]
    field[1:] *= np.array([-3, 3, -1, 1, -0.5, 0.5])[:, None]
    np.testing.assert_allclose(patches[300], field.ravel(), atol=1e-13)
    projected = (sample - mean) @ transform
    np.testing.assert_allclose(projected.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(projected.T @ projected / len(sample), np.eye(16), atol=1e-11)


@pytest.mark.parametrize("prune", [False, True])
def test_posterior_and_residuals_match_explicit_gaussians(prune):
    code, _ = _codes(prune)
    rng = np.random.default_rng(338)
    z = rng.normal(size=(41, 16))
    weights = rng.dirichlet(np.ones(24))
    means = rng.normal(0, 0.3, (24, 16))
    variances = rng.uniform(0.1, 3, size=(24, 16))
    dictionary = {"pca_mean": np.zeros(16), "pca_whitening": np.eye(16),
                  "gmm_priors": weights, "gmm_means": means, "gmm_vars": variances}
    with evaluator._modules(code) as pkg:
        q = pkg.inference.posterior(z, weights, means, variances)
        actual = pkg.inference.fisher(z, dictionary)
    residual = (z[:, None, :] - means) / np.sqrt(variances)
    ref = softmax(np.log(weights) - 0.5 * (np.log(variances) + residual**2).sum(axis=2), axis=1)
    np.testing.assert_allclose(q, ref, rtol=1e-12)
    scaled = ref[:, :, None] / np.sqrt(weights[:, None])
    terms = [(scaled * residual).mean(axis=0)]
    if not prune:
        terms.append((scaled * (residual**2 - 1)).mean(axis=0) / np.sqrt(2))
    raw = np.concatenate(terms).ravel()
    power = np.sign(raw) * np.sqrt(np.abs(raw))
    np.testing.assert_allclose(actual, power / np.linalg.norm(power), atol=1e-12)


@pytest.mark.parametrize("prune", [False, True])
def test_f1_training_reload_and_conditional_loo(strips, prune):
    x, y = strips
    code, train = _codes(prune)
    with threadpool_limits(limits=1):
        with evaluator._modules(code, train) as pkg:
            params = evaluator._numeric_arrays(pkg.training.fit(x, y))
            diag = evaluator._numeric_arrays(pkg.training.fit_diagnostics())
            again = evaluator._numeric_arrays(pkg.training.fit(x, y))
        packed = evaluator._pack(params)
        assert packed == evaluator._pack(again)
        # The evaluator separately reloads and compares both orders bit for bit.
        probs, _ = evaluator._predict(code, packed, x)
        loaded = evaluator._unpack(packed)
        with evaluator._modules(code) as pkg:
            inf = pkg.inference
            model = inf.Predictor(loaded)
            names = inf.FEATURE_NAMES
            observed = [model.observe(row) for row in x]
            matrix = inf.features_batch(x, loaded)

    width = 294 + 24 * 16 * (1 if prune else 2)
    assert len(names) == len(set(names)) == width
    assert names[:294] == seed.FEATURE_NAMES
    assert names[294] == "fv.mean.g00.pc00"
    assert any(n.startswith("fv.variance.") for n in names) == (not prune)
    assert matrix.shape == (len(x), width)
    np.testing.assert_array_equal(matrix[:, :294], seed.features_batch(x))
    np.testing.assert_array_equal(matrix, [row[0] for row in observed])
    np.testing.assert_allclose(np.linalg.norm(matrix[:, 294:], axis=1), 1)
    for idx, (_, _, quality) in enumerate(observed):
        for k, v in seed.quality(x[idx]).items():
            np.testing.assert_array_equal(quality[k], v)
    scores = np.stack([row[1] for row in observed])
    np.testing.assert_allclose(scores, matrix @ loaded["coef"] + loaded["bias"], atol=1e-12)
    np.testing.assert_array_equal(probs, expit(scores * loaded["slope"] + loaded["offset"]))
    assert loaded["pca_whitening"].shape == (91, 16)
    assert loaded["gmm_vars"].shape == loaded["gmm_means"].shape == (24, 16)
    assert np.all(loaded["gmm_vars"] >= 0.02)
    assert np.all(loaded["gmm_priors"] > 0)
    np.testing.assert_allclose(loaded["gmm_priors"].sum(), 1)
    np.testing.assert_array_equal(diag["fit_y"], y)
    np.testing.assert_array_equal(diag["lambdas"], [0.1, 1, 10, 100, 1000])
    np.testing.assert_allclose(diag["feature_mean"], matrix.mean(axis=0))
    assert diag["feature_scale"].shape == (width,)
    # Keep the unsupervised dictionary fixed and refit the centered dual
    # regression independently after removing each row.
    ref = []
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        xx, yy = matrix[keep], y[keep]
        xc, yc = xx - xx.mean(axis=0), yy - yy.mean(axis=0)
        alpha = np.linalg.solve(xc @ xc.T + diag["best_lambda"] * np.eye(len(xc)), yc)
        ref.append(yy.mean(axis=0) + (matrix[i] - xx.mean(axis=0)) @ xc.T @ alpha)
    np.testing.assert_allclose(diag["loo_scores"], ref, atol=1e-9, rtol=1e-9)


def test_same_fit_dictionary_and_renormalized_first_order_after_pruning(strips):
    x, _ = strips
    dictionaries, vectors = [], []
    for prune in (False, True):
        code, train = _codes(prune)
        with threadpool_limits(limits=1), evaluator._modules(code, train) as pkg:
            d = pkg.training.fit_dictionary(x)
            dictionaries.append(d)
            vectors.append(pkg.inference.features(x[0], d)[294:])
    assert dictionaries[0].keys() == dictionaries[1].keys()
    for key, a in dictionaries[0].items():
        np.testing.assert_array_equal(a, dictionaries[1][key])
    first = vectors[0][:384]
    np.testing.assert_allclose(vectors[1], first / np.linalg.norm(first), atol=1e-14)


def test_flat_fit_degenerate_inference_and_corrupt_dictionary(strips):
    x, y = strips
    code, train = _codes()
    with threadpool_limits(limits=1), evaluator._modules(code, train) as pkg:
        flat = np.zeros_like(x[:4])
        p = pkg.training.fit(flat, y[:4])
        model = pkg.inference.Predictor(p)
        probs = np.stack([model.predict_proba(row) for row in (flat[0], x[0], x[3])])
        with pytest.raises(ValueError, match="F1"):
            pkg.inference.Predictor({**p, "pca_mean": np.zeros(16)})
        with pytest.raises(ValueError, match="F1"):
            pkg.inference.Predictor({**p, "gmm_vars": np.zeros((24, 16))})
        with pytest.raises(ValueError, match="Non-finite"):
            model.predict_proba(np.full_like(x[0], np.nan))
        with pytest.raises(ValueError):
            pkg.training.fit(flat[:, :, :-1], y[:4])
        remaining = pkg.training.fit_diagnostics()
    assert remaining == {}
    np.testing.assert_allclose(probs, 0.5)
