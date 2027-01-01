"""PTB-XL multilabel metrics and paired, record-level bootstrap.

Conventions follow MyCAD utils/metrics.py and its Benchmark_12_24_36
summaries. Use the CRT single-split RNG stream for all paired comparisons.
Inputs must already be aligned by record and column. Thresholds are fixed
before evaluation and never tuned inside a bootstrap sample.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    hamming_loss,
    jaccard_score,
    multilabel_confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

SUPERCLASS_NAMES = ("NORM", "MI", "STTC", "CD", "HYP")
Thresholds = float | Sequence[float] | np.ndarray | Mapping[str, float]


def _inputs(y_true, y_prob, class_names=None):
    y, p = (np.asarray(a, dtype=np.float64) for a in (y_true, y_prob))
    if y.ndim != 2 or p.ndim != 2:
        raise ValueError(f"Expected 2D arrays (N, C), got {y.shape} and {p.shape}")
    if y.shape != p.shape:
        raise ValueError(f"Shape mismatch: y_true {y.shape} vs y_prob {p.shape}")
    if class_names is not None and y.shape[1] != len(class_names):
        raise ValueError(f"Expected {len(class_names)} classes, got {y.shape[1]}")
    return (y > 0.5).astype(np.int32), p


def _threshold_vector(thresholds: Thresholds, class_names: Sequence[str]) -> np.ndarray:
    if isinstance(thresholds, Mapping):
        thresholds = [thresholds[name] for name in class_names]
    if np.isscalar(thresholds):
        return np.full(len(class_names), thresholds, dtype=np.float64)
    vector = np.asarray(thresholds, dtype=np.float64).reshape(-1)
    if vector.size != len(class_names):
        raise ValueError(f"Expected {len(class_names)} thresholds, got {vector.size}")
    return vector


def compute_threshold_free_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str] = SUPERCLASS_NAMES,
) -> dict[str, Any]:
    """Class-wise AUROC and average precision, with MyCAD's support rules.

    A constant target is excluded from both macro and weighted aggregates.
    An all-positive target still has a defined per-class average precision.
    The micro scores pool every label, including the constant columns.
    """
    y, p = _inputs(y_true, y_prob, class_names)
    support = y.sum(axis=0, dtype=np.float64)
    valid = (support > 0) & (support < len(y))
    nan = float("nan")
    result = {}
    for metric, score in (("auroc", roc_auc_score), ("auprc", average_precision_score)):
        values = np.full(len(class_names), nan)
        for c in np.flatnonzero(valid if metric == "auroc" else support > 0):
            values[c] = score(y[:, c], p[:, c])

        if valid.all():
            macro = score(y, p, average="macro")
            weighted = score(y, p, average="weighted")
        elif valid.any():
            macro = np.mean(values[valid])
            weighted = np.average(values[valid], weights=support[valid])
        else:
            macro = weighted = nan
        micro = score(y, p, average="micro") if 0 < support.sum() < y.size else nan
        result[f"macro_{metric}"] = float(macro)
        result[f"micro_{metric}"] = float(micro)
        result[f"weighted_{metric}"] = float(weighted)
        result[f"per_class_{metric}"] = dict(zip(class_names, values.tolist()))
    return result


def tune_thresholds_f1(
    y_true_val: np.ndarray,
    y_prob_val: np.ndarray,
    min_threshold: float = 0.05,
    max_threshold: float = 0.95,
    step: float = 0.005,
) -> np.ndarray:
    """Tune on dev only. Ties prefer the grid point closest to 0.5."""
    y, p = _inputs(y_true_val, y_prob_val)
    if step <= 0 or min_threshold > max_threshold:
        raise ValueError("Expected a positive step and an ordered threshold interval")
    count = round((max_threshold - min_threshold) / step) + 1
    grid = np.linspace(min_threshold, max_threshold, count).round(6)
    best = np.full(y.shape[1], 0.5)

    def above(scores):
        # A NaN never satisfies p > t. searchsorted otherwise puts it above all t.
        ordered = np.sort(scores[~np.isnan(scores)])
        return ordered.size - np.searchsorted(ordered, grid, side="right")

    for c in range(y.shape[1]):
        positives = y[:, c].astype(bool)
        if not positives.any():
            continue
        tp = above(p[positives, c])
        f1 = 2.0 * tp / (above(p[:, c]) + positives.sum())
        ties = grid[np.isclose(f1, f1.max(), atol=1e-12, rtol=0)]
        best[c] = ties[np.argmin(np.abs(ties - 0.5))]
    return best


def compute_thresholded_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: Thresholds = 0.5,
    class_names: Sequence[str] = SUPERCLASS_NAMES,
) -> dict[str, Any]:
    """Compute multilabel decisions with a strict greater-than comparison."""
    y, p = _inputs(y_true, y_prob, class_names)
    t = _threshold_vector(thresholds, class_names)
    pred = (p > t).astype(np.int32)
    acc = float(accuracy_score(y, pred))
    result = {
        "subset_acc": acc,
        "subset_accuracy": acc,
        "hamming_loss": float(hamming_loss(y, pred)),
        "jaccard_samples": float(jaccard_score(y, pred, average="samples", zero_division=0)),
    }
    for average in ("macro", "micro", "weighted", "samples"):
        result[f"f1_{average}"] = float(f1_score(y, pred, average=average, zero_division=0))
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, average=None, zero_division=0
    )
    matrices = multilabel_confusion_matrix(y, pred)
    result["thresholds"] = dict(zip(class_names, t.tolist()))
    result["per_class"] = {
        name: {
            "precision": float(precision[c]),
            "recall": float(recall[c]),
            "f1": float(f1[c]),
            "threshold": float(t[c]),
            "support": int(support[c]),
            **dict(zip(("tn", "fp", "fn", "tp"), matrices[c].ravel().tolist())),
        }
        for c, name in enumerate(class_names)
    }
    return result


def evaluate_multilabel_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    val_tuned_thresholds: Thresholds | None = None,
    class_names: Sequence[str] = SUPERCLASS_NAMES,
) -> dict[str, Any]:
    """Report threshold-free, 0.5, and optionally frozen dev-threshold metrics."""
    result = {
        "threshold_free": compute_threshold_free_metrics(y_true, y_prob, class_names),
        "at_0_5": compute_thresholded_metrics(y_true, y_prob, 0.5, class_names),
    }
    if val_tuned_thresholds is not None:
        result["at_val_tuned"] = compute_thresholded_metrics(
            y_true, y_prob, val_tuned_thresholds, class_names
        )
    return result


def bootstrap_indices(n_samples: int, n_bootstrap: int = 1000, boot_seed: int = 2026) -> np.ndarray:
    """Generate one common matrix for all models in an aligned comparison."""
    if n_samples < 1 or n_bootstrap < 2:
        raise ValueError("Bootstrap needs records and at least two resamples")
    rng = np.random.default_rng(boot_seed)
    return rng.integers(0, n_samples, size=(n_bootstrap, n_samples), dtype=np.int32)


def extract_point_map(
    test_metrics: dict[str, Any], class_names: Sequence[str] = SUPERCLASS_NAMES,
) -> dict[str, float]:
    """Flatten the point estimates into the same keys as the resampled draws."""
    free = test_metrics["threshold_free"]
    points = {}
    for metric in ("auroc", "auprc"):
        points[f"macro_{metric}"] = free[f"macro_{metric}"]
        for name in class_names:
            points[f"{metric}_{name}"] = free[f"per_class_{metric}"][name]
    for suffix, short in (("at_0_5", "05"), ("at_val_tuned", "vt")):
        if suffix not in test_metrics:
            continue
        metrics = test_metrics[suffix]
        for metric in ("f1_macro", "f1_micro", "subset_acc"):
            points[f"{metric}_{suffix}"] = metrics[metric]
        for name in class_names:
            points[f"f1_{short}_{name}"] = metrics["per_class"][name]["f1"]
    return points


def compute_bootstrap_draws(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    val_tuned_thr: Thresholds | None,
    boot_indices: np.ndarray,
    class_names: Sequence[str] = SUPERCLASS_NAMES,
) -> dict[str, np.ndarray]:
    """Return per-draw arrays for the MyCAD aggregate and per-class scores.

    As in the benchmark, an undefined per-class AUROC yields a NaN macro
    AUROC for that draw. The draw stays in the sample for both models.
    """
    y, p = _inputs(y_true, y_prob, class_names)
    idx = np.asarray(boot_indices)
    if (idx.ndim != 2 or idx.shape[1] != len(y) or not idx.size
            or idx.dtype.kind not in "iu" or idx.min() < 0 or idx.max() >= len(y)):
        raise ValueError("Expected an integer bootstrap index matrix (B, N) with entries in [0, N)")
    draws = {}
    auroc = np.full((len(idx), len(class_names)), np.nan)
    auprc = np.empty_like(auroc)
    for b, rows in enumerate(idx):
        labels, probs = y[rows], p[rows]
        support = labels.sum(axis=0)
        valid = (support != 0) & (support != len(rows))
        # Match sklearn's constant-column values across versions that warn or
        # raise. AP is 0 for no positives and 1 for all positives in these draws.
        auprc[b] = support == len(rows)
        if valid.any():
            if not valid.all():
                labels, probs = labels[:, valid], probs[:, valid]
            auroc[b, valid] = roc_auc_score(labels, probs, average=None)
            auprc[b, valid] = average_precision_score(labels, probs, average=None)
    for metric, scores in (("auroc", auroc), ("auprc", auprc)):
        draws[f"macro_{metric}"] = scores.mean(axis=1)
        for c, name in enumerate(class_names):
            draws[f"{metric}_{name}"] = scores[:, c]

    for suffix, short, threshold in (("at_0_5", "05", 0.5), ("at_val_tuned", "vt", val_tuned_thr)):
        if threshold is None:
            continue
        pred = p > _threshold_vector(threshold, class_names)
        hit = pred & (y == 1)
        # F1 denominator is the count of predicted positives plus actual positives.
        total = pred + y
        exact = (pred == y).all(axis=1)
        per_class = np.empty((len(idx), len(class_names)))
        micro = np.empty(len(idx))
        subset = np.empty(len(idx))
        for b, rows in enumerate(idx):
            numerator = 2.0 * hit[rows].sum(axis=0)
            denom = total[rows].sum(axis=0)
            per_class[b] = numerator / np.maximum(denom, 1)
            micro[b] = numerator.sum() / max(denom.sum(), 1)
            subset[b] = exact[rows].mean()
        draws[f"f1_macro_{suffix}"] = per_class.mean(axis=1)
        draws[f"f1_micro_{suffix}"] = micro
        draws[f"subset_acc_{suffix}"] = subset
        for c, name in enumerate(class_names):
            draws[f"f1_{short}_{name}"] = per_class[:, c]
    return draws


def summarize_marginal_ci(point_est: float, samples: np.ndarray) -> dict[str, float]:
    """MyCAD's percentile interval and sample deviation, both propagating NaN."""
    low, high = np.percentile(samples, [2.5, 97.5])
    return {
        "point": float(point_est),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "boot_std": float(np.std(samples, ddof=1)),
    }


def summarize_paired_diff(
    point_a: float, point_b: float, draws_a: np.ndarray, draws_b: np.ndarray,
) -> dict[str, Any]:
    """MyCAD's percentile CI of A minus B and two-sided add-one p-value.

    A NaN difference propagates to the mean, standard deviation and interval.
    It counts toward the full resample denominator but neither tail count.
    """
    a, b = np.asarray(draws_a), np.asarray(draws_b)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("Paired draws must be aligned one-dimensional arrays")
    diff = a - b
    low, high = np.percentile(diff, [2.5, 97.5])
    p_le = float((np.sum(diff <= 0) + 1.0) / (len(diff) + 1.0))
    p_ge = float((np.sum(diff >= 0) + 1.0) / (len(diff) + 1.0))
    return {
        "model_a_point": float(point_a),
        "model_b_point": float(point_b),
        "delta": float(point_a - point_b),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "boot_mean_delta": float(np.mean(diff)),
        "boot_std_delta": float(np.std(diff, ddof=1)),
        "p_value_two_sided": min(1.0, 2.0 * min(p_le, p_ge)),
        "statistically_significant_95": bool(low > 0 or high < 0),
    }


def paired_bootstrap(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    thresholds_a: Thresholds | None = None,
    thresholds_b: Thresholds | None = None,
    *,
    n_bootstrap: int = 1000,
    boot_seed: int = 2026,
    class_names: Sequence[str] = SUPERCLASS_NAMES,
) -> dict[str, Any]:
    """Compare aligned predictions, optionally with each model's own dev thresholds.

    n_valid_pairs is diagnostic only. Always check it before interpreting
    a p-value, since the MyCAD calculation retains all draws in its denominator.
    """
    if (thresholds_a is None) != (thresholds_b is None):
        raise ValueError("Supply dev thresholds for both models or neither")
    indices = bootstrap_indices(len(y_true), n_bootstrap, boot_seed)
    result = {"n_bootstrap": n_bootstrap, "boot_seed": boot_seed}
    draws = []
    for model, prob, threshold in (("model_a", prob_a, thresholds_a), ("model_b", prob_b, thresholds_b)):
        scores = evaluate_multilabel_predictions(y_true, prob, threshold, class_names)
        points = extract_point_map(scores, class_names)
        samples = compute_bootstrap_draws(y_true, prob, threshold, indices, class_names)
        draws.append(samples)
        result[model] = {k: summarize_marginal_ci(v, samples[k]) for k, v in points.items()}
    a, b = draws
    result["metrics"] = {
        k: summarize_paired_diff(result["model_a"][k]["point"], result["model_b"][k]["point"], a[k], b[k])
        for k in a
    }
    result["n_valid_pairs"] = {k: int((np.isfinite(a[k]) & np.isfinite(b[k])).sum()) for k in a}
    return result
