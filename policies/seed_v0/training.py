"""Fit-only ridge selection by exact leave-one-out error, then monotone calibration."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular

from .inference import features_batch


_LAMBDAS = np.array([0.1, 1.0, 10.0, 100.0, 1000.0])
_diagnostics = {}


def _calibrate(scores, y):
    """Fit a one-dimensional shared-variance Gaussian discriminant per label.

    The prior uses a half-count on each side. A missing or singleton group
    and a reversed ordering both give a constant prior. The variance floor
    protects perfectly separated groups of identical scores.
    """
    n_pos = y.sum(axis=0)
    n_neg = len(y) - n_pos
    mean_pos = (scores * y).sum(axis=0) / np.maximum(n_pos, 1)
    mean_neg = (scores * (1 - y)).sum(axis=0) / np.maximum(n_neg, 1)
    residual = scores - np.where(y > 0, mean_pos, mean_neg)
    variance = np.square(residual).sum(axis=0) / max(len(y) - 2, 1)
    slope = np.maximum(mean_pos - mean_neg, 0) / np.maximum(variance, 1e-12)
    slope[(n_pos < 2) | (n_neg < 2)] = 0
    log_prior_odds = np.log((n_pos + 0.5) / (n_neg + 0.5))
    return slope, log_prior_odds - slope * (mean_pos + mean_neg) / 2


def fit(X_fit: np.ndarray, y_fit: np.ndarray) -> dict[str, np.ndarray]:
    """Use unpenalized intercepts and one shared penalty for all five labels.

    Features have fixed physical scales. Centering alone leaves their scales
    unchanged and makes the intercept orthogonal to every feature column.
    """
    _diagnostics.clear()
    y = np.array(y_fit, dtype=np.float64, copy=True)
    n = len(X_fit)
    if n < 2 or y.shape != (n, 5) or not ((y == 0) | (y == 1)).all():
        raise ValueError("Expected at least two records with binary labels of shape (N, 5)")
    x = np.asarray(features_batch(X_fit), dtype=np.float64)
    if x.ndim != 2 or x.shape[0] != n or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("Expected a finite, non-empty feature matrix with N rows")

    mean_x = x.mean(axis=0)
    mean_y = y.mean(axis=0)
    xc = x - mean_x
    yc = y - mean_y
    gram = xc.T @ xc
    rhs = xc.T @ yc
    identity = np.eye(x.shape[1])
    losses = np.empty_like(_LAMBDAS)
    best_loss = np.inf
    for i, penalty in enumerate(_LAMBDAS):
        factor = cho_factor(gram + penalty * identity, lower=True, check_finite=False)
        coef = cho_solve(factor, rhs, check_finite=False)
        # H = 11ᵀ/n + Xc (Xcᵀ Xc + λI)⁻¹ Xcᵀ. Only its diagonal is needed.
        z = solve_triangular(factor[0], xc.T, lower=True, check_finite=False)
        leverage = 1 / n + np.einsum("ij,ij->j", z, z)
        if (leverage >= 1).any():
            raise ArithmeticError("Insufficient precision for leave-one-out residuals")
        loo = y - (yc - xc @ coef) / (1 - leverage[:, None])
        losses[i] = np.square(y - loo).mean()
        # The grid is ascending. Exact ties favor the stronger penalty.
        if losses[i] <= best_loss:
            best_loss = losses[i]
            best_lambda = penalty
            best_coef = coef
            best_loo = loo

    slope, offset = _calibrate(best_loo, y)
    # These scales are for post-hoc feature comparisons only.
    scale = np.sqrt(gram.diagonal() / n)
    scale[np.ptp(x, axis=0) == 0] = 1
    _diagnostics.update(
        loo_scores=best_loo,
        fit_y=y,
        lambdas=_LAMBDAS,
        losses=losses,
        best_lambda=np.array(best_lambda),
        feature_mean=mean_x,
        feature_scale=scale,
    )
    return {
        "coef": best_coef,
        "bias": mean_y - mean_x @ best_coef,
        "slope": slope,
        "offset": offset,
    }


def fit_diagnostics() -> dict[str, np.ndarray]:
    """Training-only arrays. A failed fit must not expose a previous run."""
    return {key: value.copy() for key, value in _diagnostics.items()}
