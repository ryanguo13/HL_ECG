"""Synthetic fixtures only. Optional parity checks read MyCAD source code."""

from __future__ import annotations

import ast
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from harness import metrics as m


@pytest.fixture(scope="module")
def reference():
    root = Path(r"C:\Users\jguo121\Documents\MyCAD")
    core = root / "utils/metrics.py"
    suite = root / "scripts/Benchmark_12_24_36/evaluation/evaluate_12_24_36_suite.py"
    if not core.is_file() or not suite.is_file():
        pytest.skip("Optional local MyCAD source is unavailable")
    namespace = runpy.run_path(str(core))
    # Avoid importing the training stack or running any I/O from the benchmark.
    names = {"compute_bootstrap_draws", "extract_point_map", "summarize_marginal_ci",
             "summarize_paired_diff"}
    tree = ast.parse(suite.read_text(encoding="utf-8-sig"))
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    exec(compile(tree, str(suite), "exec"), namespace)
    return SimpleNamespace(**namespace)


def assert_identical(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            assert_identical(actual[key], value)
    elif isinstance(expected, (np.ndarray, float)):
        a, b = np.asarray(actual), np.asarray(expected)
        assert a.dtype == b.dtype and a.shape == b.shape
        assert a.tobytes() == b.tobytes()
    else:
        assert type(actual) is type(expected) and actual == expected


def data():
    rng = np.random.default_rng(552)
    y = rng.integers(0, 2, size=(83, 5), dtype=np.int32)
    p, q = rng.random((2, *y.shape))
    return y, p.round(1), q.astype(np.float32)


@pytest.mark.integration
@pytest.mark.parametrize("case", ["ties", "float32", "constant", "no_pos", "no_neg", "soft_labels"])
def test_all_metrics_bitwise_mycad(reference, case):
    y, p, q = data()
    if case == "float32":
        p = q
    elif case == "constant":
        y[:, 0] = 1
        y[:, -1] = 0
    elif case in ("no_pos", "no_neg"):
        y.fill(int(case == "no_neg"))
    elif case == "soft_labels":
        y = p
        p = q
    assert m.SUPERCLASS_NAMES == reference.SUPERCLASS_NAMES
    for grid in [(), (0.17, 0.69, 0.07)]:
        actual = m.tune_thresholds_f1(y, p, *grid)
        assert_identical(actual, reference.tune_thresholds_f1(y, p, *grid))
    by_name = dict(reversed(list(zip(m.SUPERCLASS_NAMES, actual))))
    for thresholds in (None, by_name):
        result = m.evaluate_multilabel_predictions(y, p, thresholds)
        expected = reference.evaluate_multilabel_predictions(y, p, thresholds)
        assert_identical(result, expected)


def test_threshold_boundary_ties_and_no_positives():
    y = [[1, 1, 0], [0, 0, 0]]
    p = [[0.5, 1, 0.9], [0.4, 0, 0.8]]
    np.testing.assert_array_equal(m.tune_thresholds_f1(y, p), [0.495, 0.5, 0.5])
    # Equally distant ties keep the earlier grid point. An absent class keeps 0.5.
    np.testing.assert_array_equal(m.tune_thresholds_f1(y, p, 0.25, 0.75, 0.5), [0.25, 0.25, 0.5])
    np.testing.assert_array_equal(m.tune_thresholds_f1([[1], [0]], [[np.nan], [0.55]]), [0.5])
    metrics = m.compute_thresholded_metrics(y, p, [0.5, 0.5, 0.8], ("a", "b", "c"))
    assert metrics["per_class"]["a"]["fn"] == 1
    assert metrics["per_class"]["b"]["tp"] == 1
    assert metrics["per_class"]["c"]["fp"] == 1
    assert metrics["subset_acc"] == metrics["subset_accuracy"] == 0.5


def test_constant_columns_and_tied_ranks():
    y = [[0, 1, 0], [0, 1, 1]]
    result = m.compute_threshold_free_metrics(y, np.full((2, 3), 0.2), ("a", "b", "c"))
    assert result["macro_auroc"] == result["weighted_auroc"] == 0.5
    assert result["macro_auprc"] == result["weighted_auprc"] == 0.5
    assert np.isnan(result["per_class_auprc"]["a"])
    assert result["per_class_auprc"]["b"] == 1.0
    assert np.isnan(result["per_class_auroc"]["b"])
    assert result["micro_auprc"] == result["micro_auroc"] == 0.5


def test_validation_errors():
    y, p, q = data()
    with pytest.raises(ValueError, match="2D"):
        m.tune_thresholds_f1(y.ravel(), p)
    with pytest.raises(ValueError, match="mismatch"):
        m.compute_threshold_free_metrics(y, p[:-1])
    with pytest.raises(ValueError, match="classes"):
        m.compute_thresholded_metrics(y[:, :3], p[:, :3])
    with pytest.raises(ValueError, match="thresholds"):
        m.compute_thresholded_metrics(y, p, [0.4])
    with pytest.raises(ValueError, match="both models"):
        m.paired_bootstrap(y, p, q, thresholds_a=[0.5] * 5)
    with pytest.raises(ValueError, match="index matrix"):
        m.compute_bootstrap_draws(y, p, None, np.full((3, len(y)), -1))
    with pytest.raises(ValueError, match="aligned"):
        m.summarize_paired_diff(1.0, 1.0, np.ones(10), np.ones((10, 1)))


def test_default_resampling_and_sign_test():
    actual = m.bootstrap_indices(13)
    expected = np.random.default_rng(2026).integers(0, 13, size=(1000, 13), dtype=np.int32)
    assert_identical(actual, expected)
    a = np.ones(1000)
    result = m.summarize_paired_diff(1, 0, a, np.zeros_like(a))
    assert result["ci95_low"] == result["ci95_high"] == result["delta"] == 1
    assert result["p_value_two_sided"] == 2 / 1001
    assert result["statistically_significant_95"]
    # NaNs propagate through moments and percentiles. Both tails use all draws.
    r = m.summarize_paired_diff(1, 0, [np.nan, 1, 3, 3], [17, 0, np.nan, 2])
    for field in ("ci95_low", "ci95_high", "boot_mean_delta", "boot_std_delta"):
        assert np.isnan(r[field])
    assert r["p_value_two_sided"] == 2 / 5
    assert not r["statistically_significant_95"]


def test_bootstrap_with_constant_resampled_columns():
    y = np.array([[0, 1, 0], [1, 1, 0], [1, 0, 1]])
    idx = np.array([[0, 0, 0], [0, 1, 1], [0, 1, 2]])
    draws = m.compute_bootstrap_draws(y, y, None, idx, ("a", "b", "c"))
    np.testing.assert_array_equal(draws["macro_auroc"], [np.nan, np.nan, 1])
    np.testing.assert_array_equal(draws["auroc_a"], [np.nan, 1, 1])
    np.testing.assert_array_equal(draws["macro_auprc"], [1 / 3, 2 / 3, 1])
    summary = m.summarize_marginal_ci(1.0, draws["macro_auroc"])
    for field in ("ci95_low", "ci95_high", "boot_std"):
        assert np.isnan(summary[field])


@pytest.mark.integration
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.filterwarnings("ignore:Only one class is present in y_true")
@pytest.mark.filterwarnings("ignore:No positive class found in y_true")
def test_paired_bootstrap_bitwise_mycad(reference, sparse):
    y, p, q = data()
    if sparse:
        # Each class has only one positive. Some resamples miss it altogether.
        y, p, q = np.eye(5, dtype=np.int32), p[:5], q[:5]
    idx = m.bootstrap_indices(len(y), 11)
    ta = np.linspace(0.2, 0.6, 5)
    tb = np.linspace(0.1, 0.5, 5)
    actual = m.paired_bootstrap(y, p, q, ta, tb, n_bootstrap=11)
    points, draws = [], []
    for model, prob, thr in (("model_a", p, ta), ("model_b", q, tb)):
        original = reference.evaluate_multilabel_predictions(y, prob, thr)
        pt = reference.extract_point_map(original)
        d = reference.compute_bootstrap_draws(y, prob, thr, idx)
        assert_identical(m.extract_point_map(original), pt)
        assert_identical(m.compute_bootstrap_draws(y, prob, thr, idx), d)
        assert_identical(actual[model], {k: reference.summarize_marginal_ci(pt[k], d[k]) for k in pt})
        points.append(pt)
        draws.append(d)
    assert len(actual["metrics"]) == 28
    if sparse:
        assert 0 < actual["n_valid_pairs"]["auroc_NORM"] < 11
        assert np.isnan(actual["metrics"]["auroc_NORM"]["ci95_low"])
    else:
        assert set(actual["n_valid_pairs"].values()) == {11}
    for k, result in actual["metrics"].items():
        valid = np.isfinite(draws[0][k]) & np.isfinite(draws[1][k])
        assert actual["n_valid_pairs"][k] == valid.sum()
        expected = reference.summarize_paired_diff(points[0][k], points[1][k], draws[0][k], draws[1][k])
        assert_identical(result, expected)


def test_identical_predictions_give_zero_paired_difference():
    y, p, _ = data()
    result = m.paired_bootstrap(y, p, p, n_bootstrap=5, boot_seed=42)
    assert "f1_macro_at_val_tuned" not in result["metrics"]
    for score in result["metrics"].values():
        assert score["delta"] == score["ci95_low"] == score["ci95_high"] == 0
        assert score["p_value_two_sided"] == 1
        assert not score["statistically_significant_95"]
