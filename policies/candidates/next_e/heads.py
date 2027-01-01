"""Fold-local closed-form ridge paths, with a shared T factorization."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def _penalized(gram, value):
    a = gram.copy(order="F")
    a.flat[::len(a)+1] += value
    return cho_factor(a, lower=True, overwrite_a=True, check_finite=False)


def paths(x, y, additions, lambdas, multipliers):
    """Solve the block normal equations. No validation-dependent statistics."""
    mean = x.mean(axis=0)
    prior = y.mean(axis=0)
    centered = x - mean
    target = y - prior
    gram = centered.T @ centered
    rhs = centered.T @ target
    controls = {}
    for name, z in additions.items():
        mu = z.mean(axis=0)
        block = z - mu
        scale = np.zeros_like(mu)
        active = np.ptp(z, axis=0) > 0
        scale[active] = 0.1 / block[:, active].std(axis=0)
        block *= scale
        controls[name] = (mu, scale, centered.T @ block, block.T @ block, block.T @ target)
    result = {key: [] for key in ("T", *controls)}
    for penalty in lambdas:
        factor = _penalized(gram, penalty)
        base = cho_solve(factor, rhs, check_finite=False)
        result["T"].append((base, prior - mean @ base))
        for name, (mu, scale, cross, small, right) in controls.items():
            bridge = cho_solve(factor, cross, check_finite=False)
            schur = small - cross.T @ bridge
            residual = right - cross.T @ base
            for multiplier in multipliers:
                extra = cho_solve(_penalized(schur, penalty * multiplier), residual, check_finite=False)
                old = base - bridge @ extra
                new = scale[:, None] * extra
                result[name].append((np.vstack((old, new)), prior - mean @ old - mu @ new))
    return result
