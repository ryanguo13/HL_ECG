"""Two ridge stages, calibrated exclusively from nested leave-one-out scores."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular

from policies.seed_v0.training import _calibrate
from .review import features_batch, review_design


FIRST_PENALTY = 1.  # Frozen from seed_v0 before fitting this candidate.
REVIEW_PENALTY = 1.
_diagnostics = {}


def _review_fit(design, residual):
    transpose = design.swapaxes(-1, -2)
    penalty = REVIEW_PENALTY * np.eye(design.shape[-1])
    penalty[-1, -1] = 0.  # Do not regularize the intercept.
    return np.linalg.solve(transpose @ design + penalty, transpose @ residual)


def _outer_scores(z, d, r, y, physical, first_loo, design):
    """Review row i using scores for each j fitted without either i or j."""
    n = len(y)
    scores = np.empty_like(y)
    for start in range(0, n, 32):
        held = np.arange(start, min(start + 32, n))
        diagonal = (np.arange(len(held)), held)
        # H = 11'/n + ZZ'. Only these rows of H are needed at once.
        hat = z[held] @ z.T + 1 / n
        hat[diagonal] = 0.
        denom = d - np.square(hat) / d[held, None]
        if (denom <= 0).any():
            raise ArithmeticError("Insufficient precision for double deletion")
        # Schur complement of the two-row deletion system. The i == j
        # placeholder is excluded, including its intercept, before solving.
        residual = hat[:, :, None] * (r[held] / d[held, None])[:, None, :]
        residual += r
        residual /= denom[:, :, None]
        inner = review_design(physical, y - residual)
        inner[diagonal] = 0.
        correction = _review_fit(inner, residual)
        scores[held] = first_loo[held] + np.einsum("bi,bij->bj", design[held], correction)
    return scores


def _fit_scores(x, physical, y):
    mean_x, mean_y = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x - mean_x, y - mean_y
    factor = cho_factor(xc.T @ xc + FIRST_PENALTY * np.eye(x.shape[1]), lower=True)
    coef = cho_solve(factor, xc.T @ yc)
    bias = mean_y - mean_x @ coef
    z = solve_triangular(factor[0], xc.T, lower=True).T
    d = 1 - 1 / len(y) - np.einsum("ij,ij->i", z, z)
    if (d <= 0).any():
        raise ArithmeticError("Insufficient precision for leave-one-out residuals")
    r = yc - xc @ coef
    first_loo = y - r / d[:, None]
    design = review_design(physical, first_loo)
    loo = _outer_scores(z, d, r, y, physical, first_loo, design)

    # Deploy one fit on all rows. Only leave-one-out first-stage predictions
    # enter the second-stage design and the residual target.
    correction = _review_fit(design, y - first_loo)
    slope, offset = _calibrate(loo, y)
    artifact = {
        "coef": np.vstack((coef, correction[:-1])),
        "first_bias": bias,
        "bias": bias + correction[-1],
        "slope": slope,
        "offset": offset,
    }
    return artifact, first_loo, design[:, :-1], loo


def fit(X_fit, y_fit):
    _diagnostics.clear()
    y = np.array(y_fit, dtype=np.float64, copy=True)
    n = len(X_fit)
    if n < 3 or y.shape != (n, 5) or not ((y == 0) | (y == 1)).all():
        raise ValueError("Expected at least three records and binary labels of shape (N, 5)")
    x, physical = features_batch(X_fit)
    artifact, first_loo, review, loo = _fit_scores(x, physical, y)
    observed = np.column_stack((x, review))
    scale = observed.std(axis=0)
    scale[np.ptp(observed, axis=0) == 0] = 1.
    _diagnostics.update(
        fit_y=y, first_loo_scores=first_loo, loo_scores=loo,
        feature_mean=observed.mean(axis=0), feature_scale=scale,
        lambdas=np.array([FIRST_PENALTY]), best_lambda=np.array(FIRST_PENALTY),
        review_lambda=np.array(REVIEW_PENALTY),
        losses=np.array([np.square(y - loo).mean()]),
    )
    return artifact


def fit_diagnostics():
    return {key: value.copy() for key, value in _diagnostics.items()}
