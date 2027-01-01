"""Independent small-matrix checks for the arena's block penalty control."""

from itertools import product
from pathlib import Path

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from harness.audit_rules import PolicyViolation
from harness.evaluate_policy import _compile, _modules
from scripts.block_control import training_source
from scripts.build_candidate import sources


SEED = (Path(__file__).resolve().parents[1] / "policies/seed_v0/training.py").read_bytes()
GRID = list(product((0.1, 1., 10., 100., 1000.), (0.1, 1., 10.)))


def _solver(split=None):
    inference = _compile("inference.py", b"def features_batch(x): return x")
    training = SEED if split is None else training_source(SEED, split)
    return _modules(inference, _compile("training.py", training))


def _refit(x, y, split, penalty, ratio):
    # Solve the augmented least squares problem directly with a free intercept.
    n, d = x.shape
    design = np.column_stack((np.ones(n), x))
    weights = np.array([penalty] * split + [penalty * ratio] * (d - split))
    reg = np.column_stack((np.zeros(d), np.diag(np.sqrt(weights))))
    targets = np.vstack((y, np.zeros((d, 5))))
    return np.linalg.lstsq(np.vstack((design, reg)), targets, rcond=None)[0]


@pytest.mark.parametrize(("n", "d", "split"), [(17, 7, 3), (8, 12, 11)])
def test_all_pairs_against_held_out_refits(n, d, split):
    rng = np.random.default_rng(908)
    x = rng.normal(size=(n, d)) + 1.25
    x[:, 1] = 2.
    x[:, -1] = x[:, 0] * 3.
    y = rng.integers(0, 2, size=(n, 5)).astype(float)
    y[:, :2] = x[:, [0, 2]] > 1.25
    x.flags.writeable = y.flags.writeable = False
    with _solver(split) as pkg:
        params = pkg.training.fit(x, y)
        obs = pkg.training.fit_diagnostics()
    with _solver() as pkg:
        pkg.training.fit(x, y)
        shared = pkg.training.fit_diagnostics()
    np.testing.assert_array_equal(np.column_stack((obs["lambdas"], obs["ratios"])), GRID)
    np.testing.assert_array_equal(obs["losses"][obs["ratios"] == 1.], shared["losses"])
    loo = np.empty((len(GRID), n, 5))
    for j, pair in enumerate(GRID):
        for i in range(n):
            keep = np.arange(n) != i
            coef = _refit(x[keep], y[keep], split, *pair)
            loo[j, i] = coef[0] + x[i] @ coef[1:]
    losses = np.square(loo - y).mean(axis=(1, 2))
    best = np.argmin(losses)
    np.testing.assert_allclose(obs["losses"], losses, rtol=1e-10, atol=1e-12)
    assert (obs["best_lambda"], obs["best_ratio"]) == GRID[best]
    np.testing.assert_allclose(obs["loo_scores"], loo[best], atol=1e-10)
    expected = _refit(x, y, split, *GRID[best])
    np.testing.assert_allclose(params["coef"], expected[1:], atol=1e-10)
    np.testing.assert_allclose(params["bias"], expected[0], atol=1e-10)
    assert set(params) == {"coef", "bias", "slope", "offset"}


def test_priority_of_parent_penalty_then_ratio_on_ties():
    # A zero parent column makes three pairs with the same product equivalent.
    x = np.column_stack((np.zeros(12), np.repeat([-1., 1.], 6)))
    y = np.tile((x[:, 1] > 0)[:, None], (1, 5))
    y[[0, 6]] = ~y[[0, 6]]
    with _solver(1) as pkg:
        pkg.training.fit(x, y)
        product_tie = pkg.training.fit_diagnostics()
        pkg.training.fit(np.zeros_like(x), y)
        all_tie = pkg.training.fit_diagnostics()
    losses = product_tie["losses"]
    assert losses[2] == losses[4] == losses[6] == min(losses)
    assert (product_tie["best_lambda"], product_tie["best_ratio"]) == (10., .1)
    assert np.ptp(all_tie["losses"]) == 0.
    assert (all_tie["best_lambda"], all_tie["best_ratio"]) == (1000., 10.)


def test_f1_dictionary_and_original_inference_still_work():
    inference, training = sources("F1", prune=True)
    revised = training_source(training, 294)
    assert revised == training_source(training, 294)
    x = np.random.default_rng(93).normal(0., .08, size=(5, 12, 5000))
    y = np.eye(5)
    with threadpool_limits(limits=1), _modules(
        _compile("inference.py", inference), _compile("training.py", revised)
    ) as pkg:
        params = pkg.training.fit(x, y)
        diag = pkg.training.fit_diagnostics()
        proba = pkg.inference.Predictor(params).predict_proba(x[0])
    assert {"gmm_means", "gmm_vars", "pca_whitening"} <= params.keys()
    assert diag["losses"].shape == (15,)
    assert proba.shape == (5,) and np.isfinite(proba).all()


def test_invalid_splits_and_template_drift_fail_closed():
    for split in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="split"):
            training_source(SEED, split)
    with _solver(2) as pkg:
        pkg.training.fit(np.ones((5, 3)), np.eye(5))
        with pytest.raises(ValueError, match="nonempty"):
            pkg.training.fit(np.ones((5, 2)), np.eye(5))
        remaining = pkg.training.fit_diagnostics()
    assert remaining == {}
    with pytest.raises(ValueError, match="template"):
        training_source(training_source(SEED, 583), 583)
    with pytest.raises(PolicyViolation):
        training_source(SEED + b"\nimport os\n", 583)
