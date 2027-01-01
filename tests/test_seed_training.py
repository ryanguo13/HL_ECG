"""Synthetic-only checks for the seed's ridge path, calibration and artifact."""

from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

from harness.evaluate_policy import _compile, _modules, _unpack, evaluate_dev


POLICY = Path(__file__).resolve().parents[1] / "policies" / "seed_v0"
GRID = np.array([0.1, 1.0, 10.0, 100.0, 1000.0])


def audited_solver():
    # Exercise the actual training module under runtime_guard, with synthetic
    # features in place of ECGs so that individual regressions have known inputs.
    inference = _compile("inference.py", b"def features_batch(x): return x")
    training = _compile("training.py", (POLICY / "training.py").read_bytes())
    return _modules(inference, training)


def direct_ridge(x, y, penalty):
    """Independent augmented least squares, intercept in the first column."""
    design = np.column_stack([np.ones(len(x)), x])
    reg = np.sqrt(penalty) * np.eye(design.shape[1])[1:]
    target = np.vstack([y, np.zeros((x.shape[1], y.shape[1]))])
    return np.linalg.lstsq(np.vstack([design, reg]), target, rcond=None)[0]


@pytest.mark.parametrize(("n", "d"), [(24, 6), (9, 15)])
def test_hat_diagonal_matches_leave_one_out_refits(n, d):
    rng = np.random.default_rng(324)
    x = rng.normal(size=(n, d)) + 2.5
    x[:, -1] = 8  # rank deficiency, nonzero intercept, and unequal scales
    x[:, -2] = 3 * x[:, 0]
    y = rng.integers(0, 2, size=(n, 5)).astype(float)
    y[:, :3] = x[:, :3] > 2.5
    x.flags.writeable = y.flags.writeable = False
    with audited_solver() as package:
        model = package.training.fit(x, y)
        obs = package.training.fit_diagnostics()
    loo = np.empty((len(GRID), n, 5))
    for j, penalty in enumerate(GRID):
        for i in range(n):
            keep = np.arange(n) != i
            weights = direct_ridge(x[keep], y[keep], penalty)
            loo[j, i] = weights[0] + x[i] @ weights[1:]
    losses = np.square(loo - y).mean(axis=(1, 2))
    best = np.flatnonzero(losses == losses.min())[-1]
    assert obs["best_lambda"].shape == ()
    assert obs["best_lambda"] == GRID[best]
    np.testing.assert_array_equal(obs["lambdas"], GRID)
    np.testing.assert_array_equal(obs["fit_y"], y)
    np.testing.assert_allclose(obs["losses"], losses, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(obs["loo_scores"], loo[best], rtol=1e-10, atol=1e-12)
    full = direct_ridge(x, y, GRID[best])
    np.testing.assert_allclose(model["bias"], full[0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(model["coef"], full[1:], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(obs["feature_mean"], x.mean(axis=0))
    np.testing.assert_allclose(obs["feature_scale"][:-1], x.std(axis=0)[:-1])
    assert obs["feature_scale"][-1] == 1
    assert set(model) == {"coef", "bias", "slope", "offset"}
    for value in (*model.values(), *obs.values()):
        assert type(value) is np.ndarray and value.dtype == np.float64
        assert np.isfinite(value).all()


def test_equal_errors_prefer_largest_penalty_and_constant_features():
    x = np.full((6, 4), 2.0, dtype=np.float32)
    y = np.eye(6, 5, dtype=np.int8)
    with audited_solver() as package:
        model = package.training.fit(x, y)
        d = package.training.fit_diagnostics()
        d["lambdas"][:] = -1
        fresh = package.training.fit_diagnostics()
    np.testing.assert_array_equal(fresh["lambdas"], GRID)
    np.testing.assert_array_equal(d["losses"], np.repeat(d["losses"][0], len(GRID)))
    np.testing.assert_allclose(d["loo_scores"], (y.sum(axis=0) - y) / 5, atol=1e-15)
    assert d["best_lambda"] == 1000
    np.testing.assert_array_equal(model["coef"], 0)
    np.testing.assert_array_equal(model["slope"], 0)
    np.testing.assert_allclose(expit(model["offset"]), 1.5 / 7)


def test_monotone_discriminant_and_smoothed_fallbacks():
    y = np.zeros((6, 5))
    y[3:, :2] = 1
    y[:, 2] = 1
    y[-1, 4] = 1
    scores = np.tile([0.1, 0.2, 0.3, 0.6, 0.7, 0.8], (5, 1)).T.copy()
    scores[:, 1] *= -1
    with audited_solver() as package:
        slope, offset = package.training._calibrate(scores, y)
        perfect = package.training._calibrate(y, y)
    # Means 0.2 and 0.7, pooled within-class variance 0.01.
    np.testing.assert_allclose(slope, [50, 0, 0, 0, 0])
    np.testing.assert_allclose(offset[0], -22.5)
    np.testing.assert_allclose(expit(offset[1:]), np.array([3.5, 6.5, 0.5, 1.5]) / 7)
    assert np.isfinite(perfect).all()
    assert (perfect[0][:2] > 0).all()


@pytest.mark.parametrize("case", ["singleton", "wrong_width", "nonbinary", "nonfinite"])
def test_bad_inputs_do_not_leak_old_diagnostics(case):
    x = np.ones((6, 2))
    y = np.eye(6, 5)
    with audited_solver() as package:
        package.training.fit(x, y)
        if case == "singleton":
            x, y = x[:1], y[:1]
        elif case == "wrong_width":
            y = y[:, :4]
        elif case == "nonbinary":
            y[0, 1] = 0.5
        else:
            x[1, 0] = np.nan
        try:
            package.training.fit(x, y)
        except ValueError:
            diagnostics = package.training.fit_diagnostics()
        else:
            diagnostics = None
    assert diagnostics == {}


def test_seed_fits_and_reloads_under_full_audit():
    rng = np.random.default_rng(152)
    waves = rng.normal(0, 0.15, size=(12, 12, 5000)).astype(np.float32)
    y = np.tile([[1, 0, 0, 0, 0], [0, 1, 1, 1, 1]], (6, 1))

    class SyntheticVault:
        def load(self, split):
            rows = {"fit": slice(0, 8), "dev": slice(8, 12)}[split]
            return waves[rows], y[rows]

    result = evaluate_dev(POLICY, vault=SyntheticVault())
    assert result.probabilities.shape == (4, 5)
    assert result.fit_diagnostics["loo_scores"].shape == (8, 5)
    np.testing.assert_array_equal(result.fit_diagnostics["fit_y"], y[:8])
    weights = _unpack(result.weights)
    assert set(weights) == {"coef", "bias", "slope", "offset"}
    assert (weights["slope"] >= 0).all()
    inference = _compile("inference.py", result.source)
    with _modules(inference) as package:
        features = package.inference.features_batch(waves[8:])
    raw = features @ weights["coef"] + weights["bias"]
    expected = expit(raw * weights["slope"] + weights["offset"])
    np.testing.assert_allclose(result.probabilities, expected, rtol=1e-10, atol=1e-12)
