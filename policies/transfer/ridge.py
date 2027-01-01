"""One shared-penalty readout on the fixed, fit-only T representation."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.special import expit

PENALTIES = (0.1, 1.0, 10.0, 100.0, 1000.0)


def _calibrate(scores, y):
    """Same Gaussian map and unsupported-class fallback as the five-label T."""
    npos = y.sum(axis=0)
    nneg = len(y) - npos
    pos = (scores * y).sum(axis=0) / np.maximum(npos, 1)
    neg = (scores * (1 - y)).sum(axis=0) / np.maximum(nneg, 1)
    error = scores - np.where(y > 0, pos, neg)
    variance = np.square(error).sum(axis=0) / max(len(y) - 2, 1)
    slope = np.maximum(pos - neg, 0) / np.maximum(variance, 1e-12)
    slope[(npos < 2) | (nneg < 2)] = 0
    offset = np.log((npos + 0.5) / (nneg + 0.5)) - slope * (pos + neg) / 2
    return slope, offset


def fit_features(x, y):
    """Fit the intercept, coefficients and monotone calibration from fit only."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if (x.ndim != 2 or y.ndim != 2 or not x.shape[1] or not y.shape[1]
            or len(x) < 2 or len(x) != len(y)
            or not np.isfinite(x).all() or not np.isin(y, (0, 1)).all()):
        raise ValueError("Expected aligned finite observations and binary targets")
    mean_x, mean_y = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x - mean_x, y - mean_y
    gram, rhs = xc.T @ xc, xc.T @ yc
    losses = []
    best_loss = np.inf
    for penalty in PENALTIES:
        system = gram.copy()
        system.flat[::len(system) + 1] += penalty
        factor = cho_factor(system, lower=True)
        beta = cho_solve(factor, rhs)
        # Only the hat diagonal is needed. Releasing this triangular solve
        # before the next penalty keeps the scratch space bounded.
        transformed = solve_triangular(factor[0], xc.T, lower=True)
        residual_scale = 1 - (1 / len(x) + np.einsum("ij,ij->j", transformed, transformed))
        del transformed
        if np.any(residual_scale <= 0):
            raise ArithmeticError("Invalid leave-one-out leverage")
        loo = y - (yc - xc @ beta) / residual_scale[:, None]
        loss = float(np.mean(np.square(y - loo)))
        losses.append(loss)
        if loss <= best_loss:  # ascending grid, exact ties prefer stronger regularization
            best_loss, chosen, coef, scores = loss, penalty, beta, loo
    slope, offset = _calibrate(scores, y)
    model = dict(coef=coef, bias=mean_y - mean_x @ coef, slope=slope, offset=offset)
    return model, scores, dict(lambdas=list(PENALTIES), losses=losses, best_lambda=chosen)


def predict_features(model, x):
    raw = np.asarray(x) @ model["coef"] + model["bias"]
    return expit(raw * model["slope"] + model["offset"])
