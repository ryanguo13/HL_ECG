"""Synthetic-only checks for the two-stage F5 policy and exact nested deletion."""

import numpy as np
import pytest
from scipy.special import expit
from threadpoolctl import threadpool_limits

from harness import evaluate_policy as evaluator
from policies.candidates.F5.builder import sources
from policies.seed_v0 import inference as seed
from policies.seed_v0.training import _calibrate


def _compiled(prune=False):
    inference, training = sources(prune)
    return evaluator._compile("inference.py", inference), evaluator._compile("training.py", training)


def _strip(width=1., gain=1., t_sign=1., rr=400):
    leads = np.array([.6, .9, .3, -.75, .15, .6, -.85, -1, .7, 1.2, 1.1, .8])
    wave = np.zeros(5000)
    for peak in range(200, 4800, rr):
        u = np.arange(5000) - peak
        wave += (
            -0.22 * np.exp(-0.5 * ((u / width + 12) / 4)**2)
            + np.exp(-0.5 * (u / width / 6)**2)
            - 0.26 * np.exp(-0.5 * ((u / width - 14) / 5)**2)
            + t_sign * 0.26 * np.exp(-0.5 * ((u - 135) / 27)**2)
        )
    return gain * leads[:, None] * wave


def _examples(n):
    x = np.stack([_strip(1 + (i % 4) / 4, 0.6 + 0.08 * i, (-1)**i, 370 + 7 * i)
                  for i in range(n)]).astype("float32")
    y = np.random.default_rng(42).integers(0, 2, (n, 5))
    y[:, 2] = np.arange(n) % 2
    y[:, 3] = np.arange(n) % 4 > 1
    x.flags.writeable = y.flags.writeable = False
    return x, y


def _refit(x, y, target):
    """Independent dual ridge with lambda one and a free intercept."""
    xc = x - x.mean(axis=0)
    yc = y - y.mean(axis=0)
    dual = np.linalg.solve(xc @ xc.T + np.eye(len(x)), yc)
    return y.mean(axis=0) + (target - x.mean(axis=0)) @ xc.T @ dual


def _brute_force(base, physical, labels, design):
    indices = np.arange(len(base))
    first, nested = np.empty_like(labels, dtype=float), np.empty_like(labels, dtype=float)
    for i in indices:
        outer = indices[indices != i]
        first[i] = _refit(base[outer], labels[outer], base[i])
        inner = np.empty((len(outer), 5))
        for k, j in enumerate(outer):
            fit = outer[outer != j]
            inner[k] = _refit(base[fit], labels[fit], base[j])
        features = design(physical[outer], inner)[:, :-1]
        query = design(physical[[i]], first[[i]])[0, :-1]
        nested[i] = first[i] + _refit(features, labels[outer] - inner, query)
    return first, nested


@pytest.mark.parametrize("prune", [False, True])
def test_nested_deletion_matches_every_pair_refit_and_calibration(prune):
    x, y = _examples(9)
    with threadpool_limits(limits=1), evaluator._modules(*_compiled(prune)) as pkg:
        infer, train = pkg.inference, pkg.training
        model = train.fit(x, y)
        diag = train.fit_diagnostics()
        base, physical = infer.features_batch(x)
        first, nested = _brute_force(base, physical, y, infer.review_design)
        review = infer.review_design(physical, first)[:, :-1]
        observed = np.column_stack((base, review))
        names = infer.FEATURE_NAMES
        held = _strip(width=1.5, t_sign=-1, rr=470)
        vec, raw, quality = infer.Predictor(model).observe(held)
        target_base, target_physical = infer.features_batch(held[None])
        first_target = _refit(base, y, target_base)
        target_review = infer.review_design(target_physical, first_target)[:, :-1]
        expected = first_target + _refit(review, y - first, target_review)
    assert names[:294] == seed.FEATURE_NAMES
    assert len(names) == len(set(names)) == (305 if prune else 308)
    assert ("f5.mi_cd" in names) == (not prune)
    np.testing.assert_array_equal(base, seed.features_batch(x))
    np.testing.assert_array_equal(diag["fit_y"], y)
    assert diag["review_lambda"] == diag["best_lambda"] == 1
    np.testing.assert_allclose(diag["first_loo_scores"], first, atol=1e-10)
    np.testing.assert_allclose(diag["loo_scores"], nested, atol=1e-10)
    np.testing.assert_allclose(diag["losses"], [np.square(y - nested).mean()], atol=1e-10)
    np.testing.assert_allclose(diag["feature_mean"], observed.mean(axis=0), atol=1e-10)
    scale = observed.std(axis=0)
    scale[np.ptp(observed, axis=0) == 0] = 1.
    np.testing.assert_allclose(diag["feature_scale"], scale, atol=1e-10)
    np.testing.assert_allclose([model["slope"], model["offset"]], _calibrate(nested, y), atol=1e-9)
    np.testing.assert_allclose(raw, expected[0], atol=1e-10)
    np.testing.assert_allclose(raw, vec @ model["coef"] + model["bias"], atol=1e-12)
    for key, value in seed.quality(held).items():
        np.testing.assert_array_equal(quality[key], value)


def test_label_flip_cannot_change_held_out_scores_across_block_boundary():
    rng = np.random.default_rng(613)
    base = rng.normal(size=(35, 7))
    base[:, -1] = 2 * base[:, 0]
    physical = rng.normal(size=(35, 5))
    y = rng.integers(0, 2, (35, 5)).astype(float)
    with threadpool_limits(limits=1), evaluator._modules(*_compiled()) as pkg:
        solver = pkg.training._fit_scores
        _, before_first, _, before = solver(base, physical, y)
        changes = []
        for i in (0, 11, 31, 32, 34):
            altered = y.copy()
            altered[i] = 1 - altered[i]
            _, after_first, _, after = solver(base, physical, altered)
            changes.append((i, after_first, after))
    for i, first, scores in changes:
        np.testing.assert_allclose(first[i], before_first[i], rtol=0, atol=1e-12)
        np.testing.assert_allclose(scores[i], before[i], rtol=0, atol=1e-12)
        assert np.max(np.abs(scores - before)) > 0.01


def test_width_voltage_direction_and_missing_gates():
    clean = _strip()
    offset = clean + np.linspace(-0.5, 0.5, 12)[:, None]
    bad = clean.copy()
    bad[2:] = 0
    waves = np.stack([clean, _strip(width=1.8), 1.7 * clean, _strip(t_sign=-1), offset,
                      np.zeros_like(clean), bad, _strip(rr=2400),
                      np.random.default_rng(555).normal(0, .1, size=clean.shape)])
    waves.flags.writeable = False
    with evaluator._modules(*_compiled()) as pkg:
        _, values = pkg.inference.features_batch(waves)
    assert 0.4 < values[0, 0] < 1.1 < values[1, 0] < 2.4
    assert values[2, 1] == pytest.approx(1.7 * values[0, 1])
    assert values[0, 2] > 0.9 and values[3, 2] < -0.9
    assert np.all((values[:, 4] >= 0) & (values[:, 4] <= 1))
    np.testing.assert_allclose(values[4], values[0], atol=1e-12)
    np.testing.assert_array_equal(values[5:], np.tile([0, 0, 0, 1, 0], (4, 1)))


@pytest.mark.parametrize("prune", [False, True])
def test_audited_roundtrip_both_directions_and_degenerate_labels(prune):
    inference, training = _compiled(prune)
    x, y = _examples(12)
    with threadpool_limits(limits=1):
        with evaluator._modules(inference, training) as pkg:
            params = evaluator._numeric_arrays(pkg.training.fit(x[:9], y[:9]))
            saved = evaluator._numeric_arrays(pkg.training.fit_diagnostics())
            original = pkg.inference.Predictor(params)
            scores = np.stack([original.raw_scores(row) for row in x[9:]])
            flat = np.zeros((3, 12, 5000))
            constant = pkg.training.fit(flat, np.ones((3, 5)))
            fallback = pkg.inference.Predictor(constant).predict_proba(x[0])
        probs, _ = evaluator._predict(inference, evaluator._pack(params), x[9:])
    assert np.all(saved["feature_scale"] > 0)
    np.testing.assert_array_equal(probs, expit(scores * params["slope"] + params["offset"]))
    np.testing.assert_allclose(fallback, 3.5 / 4)
    assert np.all(fallback > 0.5)  # No hard exclusivity, including NORM.


def test_rejected_training_clears_previous_diagnostics():
    x, y = _examples(5)
    with threadpool_limits(limits=1), evaluator._modules(*_compiled()) as pkg:
        pkg.training.fit(x, y)
        diag = pkg.training.fit_diagnostics()
        diag["fit_y"][:] = -1
        fresh = pkg.training.fit_diagnostics()
        with pytest.raises(ValueError):
            pkg.training.fit(x[:2], y[:2])
        cleared = pkg.training.fit_diagnostics()
        bad = x.copy()
        bad[0, 6, 20] = np.nan
        with pytest.raises(ValueError):
            pkg.training.fit(bad, y)
    np.testing.assert_array_equal(fresh["fit_y"], y)
    assert cleared == {}
