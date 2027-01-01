"""Training-only pairwise squared ranking loss on the centered T features."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def _gram(rows):
    return rows.T @ rows


def _pair_moments(x, positive, companion, total, no_abnormal):
    """Compute E[dd.T], E[d] for d = x_positive - x_negative under E and F."""
    # Axes: positive/negative, without/with another abnormal label, record.
    groups = np.array([[positive & ~companion, positive & companion],
                       [~positive & ~companion, ~positive & companion]])
    counts = groups.sum(axis=2)
    present = counts > 0
    # The occupied pair strata form a Cartesian product. Both joint laws
    # factor, so it suffices to assign each record its marginal probability.
    weights = {
        "E": present / present.sum(axis=1, keepdims=True) / np.maximum(counts, 1),
        "F": present / counts.sum(axis=1, keepdims=True),
    }
    sums = groups @ x

    # Reuse X.T @ X for the largest group, accumulating only differences
    # from its per-row weight. For abnormal targets, the negative group
    # without companions is always the same set of records.
    base = np.unravel_index(counts.argmax(), counts.shape)
    systems = {key: w[base] * total for key, w in weights.items()}
    for index in np.ndindex(counts.shape):
        if index == base or not present[index]:
            continue
        if index == (1, 0) and no_abnormal is not None:
            gram = no_abnormal
        else:
            gram = _gram(x[groups[index]])
        for key, w in weights.items():
            delta = w[index] - w[base]
            if delta:
                systems[key] += delta * gram

    for key, w in weights.items():
        plus, minus = (w[:, :, None] * sums).sum(axis=1)
        cross = np.outer(plus, minus)
        systems[key] -= cross + cross.T
        yield key, systems[key], plus - minus


def solve(x, y, lambdas):
    """Return E (equal nonempty strata) and F (original pair frequencies).

    x is centered on the training partition, without dividing by standard
    deviations. y has binary columns NORM, MI, STTC, CD, HYP. NORM is never
    a companion. Each output has shape (len(lambdas), x.shape[1], 5).
    The objective is E[(1 - d.T @ w)**2] + (2 * lambda / n) * ||w||**2.
    Intercepts and calibration are outside the pairwise objective.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y)
    grid = np.asarray(lambdas, dtype=np.float64)
    if x.ndim != 2 or not all(x.shape) or not np.isfinite(x).all():
        raise ValueError("x must be a finite nonempty feature matrix")
    n, d = x.shape
    if y.shape != (n, 5) or y.dtype.kind not in "buif" or not np.all((y == 0) | (y == 1)):
        raise ValueError("y must be a binary (n, 5) array")
    y = y.astype(bool, copy=False)
    if not y.any(axis=0).all() or y.all(axis=0).any():
        raise ValueError("each target requires both positive and negative examples")
    if grid.ndim != 1 or not grid.size or not np.isfinite(grid).all() or (grid <= 0).any():
        raise ValueError("lambdas must be a nonempty vector of finite positive values")

    result = {key: np.empty((grid.size, d, 5)) for key in ("E", "F")}
    abnormal_count = y[:, 1:].sum(axis=1)
    total = _gram(x)
    no_abnormal = _gram(x[abnormal_count == 0])
    for target, positive in enumerate(y.T):
        companion = abnormal_count > (positive if target else 0)
        moments = _pair_moments(x, positive, companion, total, no_abnormal if target else None)
        for key, second, first in moments:
            for i, penalty in enumerate(grid):
                system = second.copy(order="F")
                system.flat[::d + 1] += 2.0 * penalty / n
                factor = cho_factor(system, lower=True, overwrite_a=True, check_finite=False)
                result[key][i, :, target] = cho_solve(factor, first, check_finite=False)
    return result
