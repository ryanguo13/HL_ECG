"""Public aggregates and synthetic ridge fits only. Never load the real model."""

import json

import numpy as np
import pytest

from harness.metrics import SUPERCLASS_NAMES, compute_threshold_free_metrics
from scripts.next_hl.historical import _registered_fit, _shared_leverage_error
from scripts.next_hl.split import EXPECTED, PUBLIC
from scripts.record_run import _check_labels


def test_public_fit_replay_agrees_with_registration():
    saved = json.loads((PUBLIC / "historical.json").read_bytes())
    report = json.loads((PUBLIC.parent / "T/metrics.json").read_bytes())
    assert saved["split"] == "fit" and saved["policy"] == "T" and saved["n"] == 17072
    for key in ("classes", "inference_sha256", "training_sha256", "weights_sha256",
                "fit_loo", "fit_loo_scope"):
        assert saved[key] == report[key]
    assert saved["labels_sha256"] == report["label_order_sha256"]["fit"] == EXPECTED
    assert saved["best_lambda"] == report["fit_selection"]["best_lambda"]
    assert saved["best_loss"] == min(report["fit_selection"]["losses"])
    sample = saved["compatibility"]
    assert sample["n"] == 12 and sample["features"] == 1895
    assert sample["reverse_order_bitwise_equal"]
    assert max(sample["max_absolute_error"].values()) < 1e-11


def test_diagnostic_registration_checks_order_metrics_and_loss():
    y = np.tile(np.eye(5), (4, 1))
    loo = np.random.default_rng(7).normal(0, 0.4, y.shape) + y
    loss = np.square(y - loo).mean()
    digest = _check_labels(y, len(y))
    selection = {"best_lambda": 10.0, "lambdas": [1.0, 10.0], "losses": [loss, loss]}
    report = {"classes": list(SUPERCLASS_NAMES), "label_order_sha256": {"fit": digest},
              "fit_selection": selection, "fit_loo_scope": "synthetic",
              "fit_loo": compute_threshold_free_metrics(y, loo)}
    data = {key: np.array(value) for key, value in selection.items()}
    data.update(fit_y=y, loo_scores=loo)
    assert _registered_fit(report, data, len(y), digest)["best_loss"] == loss
    with pytest.raises(ValueError, match="order"):
        _registered_fit(report, {**data, "fit_y": y[::-1]}, len(y), digest)
    with pytest.raises(ValueError, match="metrics"):
        _registered_fit(report, {**data, "loo_scores": -loo}, len(y), digest)
    with pytest.raises(ValueError, match="grid"):
        _registered_fit(report, {**data, "lambdas": np.array([1.0, 100.0])}, len(y), digest)
    with pytest.raises(ValueError, match="selected loss"):
        _registered_fit(report, {**data, "loo_scores": loo + 1}, len(y), digest)


def test_shared_leverage_against_explicit_ridge_refits():
    n = 16
    rng = np.random.default_rng(11)
    x = np.column_stack((np.ones(n), rng.normal(size=(n, 3))))
    y = rng.integers(0, 2, size=(n, 5))
    penalty = np.diag([0, 0.2, 0.2, 0.2])

    def ridge(keep):
        a = x[keep]
        return np.linalg.solve(a.T @ a + penalty, a.T @ y[keep])

    indices = np.arange(n)
    fitted = x @ ridge(indices)
    loo = np.stack([x[i] @ ridge(indices != i) for i in indices])
    assert _shared_leverage_error(y, loo, fitted, n) < 1e-13
    broken = fitted.copy()
    broken[0, np.abs(y[0] - loo[0]).argmin()] += 0.05
    with pytest.raises(ValueError, match="shared leverage"):
        _shared_leverage_error(y, loo, broken, n)
    with pytest.raises(ValueError, match="Invalid shared leverage"):
        _shared_leverage_error(y, loo, y, n)
    with pytest.raises(ValueError, match="Cannot recover"):
        _shared_leverage_error(y, y, fitted, n)
