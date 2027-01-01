"""Fold-local ridge on one design, with exact output-specific coefficient zeros."""

from collections.abc import Mapping

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def _finite(value, name):
    a = np.asarray(value)
    if a.dtype.kind not in "biuf" or not np.isfinite(a).all():
        raise ValueError(f"{name} must contain finite real numbers")
    return a.astype(np.float64, copy=False)


def _inputs(x, y, z):
    x, y, z = _finite(x, "x"), _finite(y, "y"), _finite(z, "z")
    if (x.ndim != 2 or not all(x.shape) or y.ndim != 2 or not all(y.shape)
            or z.ndim != 2 or len(x) != len(y) or len(x) != len(z)):
        raise ValueError("Expected aligned training matrices x, y, z")
    return x, y, z


def _mask(value, shape):
    a = np.asarray(value)
    if a.dtype.kind != "b" or a.shape != shape:
        raise ValueError(f"Mask must be boolean with shape {shape}")
    return a


def _positive(value, name, *shapes):
    a = _finite(value, name)
    if a.shape not in shapes or (a <= 0).any():
        raise ValueError(f"{name} must be positive with shape in {shapes}")
    return a


def _requests(masks, grid, relative, base_relative, active, outputs):
    """Group by actual base penalty, then by principal submatrix and diagonal."""
    if not isinstance(masks, Mapping) or not masks:
        raise ValueError("At least one named mask is required")
    if base_relative is not None and not isinstance(base_relative, Mapping):
        raise ValueError("base_relative must be a mapping")
    for values in (relative, base_relative):
        if isinstance(values, Mapping) and not values.keys() <= masks.keys():
            raise ValueError("Penalty supplied for an unknown mask")
    shape = (len(active), outputs)
    groups = {}
    for name, mask in masks.items():
        allowed = _mask(mask, shape) & active[:, None]
        base = (base_relative or {}).get(name, np.ones(outputs))
        base = _positive(base, "base_relative", (outputs,))
        rel = relative.get(name) if isinstance(relative, Mapping) else relative
        if rel is None:
            rel = np.ones(shape)
        full = (len(grid), *shape)
        rel = np.broadcast_to(_positive(rel, "relative", shape, full), full)
        for i, (lam, mult) in enumerate(grid):
            with np.errstate(over="ignore", invalid="ignore"):
                old = _positive(lam * base, "base penalty", (outputs,))
                new = _positive(lam * mult * rel[i], "added penalty", shape)
            for j, penalty in enumerate(old):
                cols = np.flatnonzero(allowed[:, j])
                diagonal = new[cols, j]
                key = cols.tobytes(), diagonal.tobytes()
                systems = groups.setdefault(penalty, {})
                _, _, requests = systems.setdefault(key, (cols, diagonal, []))
                requests.append((name, i, j))
    return groups


def _factor(gram, penalty):
    a = gram.copy(order="F")
    a.flat[::len(a) + 1] += penalty
    return cho_factor(a, lower=True, overwrite_a=True, check_finite=False)


def paths(x, y, z, masks, grid, *, relative=None, base_relative=None):
    """Fit all requested models from exactly one training partition.

    x is the original-scale base, y the targets and z all added observations.
    Each named boolean mask has shape (z width, outputs), True for allowed.
    The grid contains ordered (lambda, multiplier) pairs. Base penalties are
    lambda * base_relative[name][output]. Added penalties in units of 0.1
    training SD are lambda * multiplier * relative, independent of the base
    factors. relative may be a mask-shaped array or one per grid point, shared
    or mapped by name. Missing factors default to one.

    Return {name: [(coef, bias), ...]} in grid order. Score raw [x, z] rows
    with a single matrix multiplication plus bias. No held-out inputs needed.
    """
    x, y, z = _inputs(x, y, z)
    grid = tuple(grid)
    if not grid:
        raise ValueError("Empty penalty grid")
    grid = _positive(grid, "grid", (len(grid), 2))
    active = np.ptp(z, axis=0) > 0
    d, q, k = x.shape[1], z.shape[1], y.shape[1]
    groups = _requests(masks, grid, relative, base_relative, active, k)
    mean, mu, prior = x.mean(0), z.mean(0), y.mean(0)
    # Even a repeated decimal can acquire a tiny residual after centering.
    fixed = np.ptp(x, axis=0) == 0
    mean[fixed] = x[0, fixed]
    u, v, target = x - mean, z - mu, y - prior
    scale = np.zeros(q)
    scale[active] = 0.1 / v[:, active].std(0)
    v *= scale
    gram, rhs = u.T @ u, u.T @ target
    cross, small, right = u.T @ v, v.T @ v, v.T @ target
    weights = {name: np.zeros((len(grid), d + q, k)) for name in masks}
    for penalty, systems in groups.items():
        factor = _factor(gram, penalty)
        base = cho_solve(factor, rhs, check_finite=False)
        if any(cols.size for cols, _, _ in systems.values()):
            bridge = cho_solve(factor, cross, check_finite=False)
            schur = small - cross.T @ bridge
            residual = right - cross.T @ base
        for cols, diagonal, requests in systems.values():
            if not cols.size:
                for name, i, j in requests:
                    weights[name][i, :d, j] = base[:, j]
                continue
            # Solve all requested right-hand sides for this system only once.
            outputs = sorted({j for _, _, j in requests})
            part = _factor(schur[np.ix_(cols, cols)], diagonal)
            extra = cho_solve(part, residual[np.ix_(cols, outputs)], check_finite=False)
            old = base[:, outputs] - bridge[:, cols] @ extra
            new = scale[cols, None] * extra
            for name, i, j in requests:
                idx = outputs.index(j)
                weights[name][i, :d, j] = old[:, idx]
                weights[name][i, d + cols, j] = new[:, idx]
    result = {}
    for name, path in weights.items():
        biases = prior - mean @ path[:, :d] - mu @ path[:, d:]
        if not np.isfinite(path).all() or not np.isfinite(biases).all():
            raise ValueError("Non-finite ridge solution")
        result[name] = list(zip(path, biases, strict=True))
    return result


def check_solution(x, y, z, mask, option, coef, bias, *, relative=None, base_relative=None):
    """Max absolute free-coordinate normal-equation and mean-score errors.

    Evaluate directly from raw training rows, without Gram matrices or Schur
    elimination. Pass only the relative factors for this model and grid point.
    Any nonzero forbidden or constant coefficient is a hard error.
    """
    x, y, z = _inputs(x, y, z)
    d, q, k = x.shape[1], z.shape[1], y.shape[1]
    allowed = _mask(mask, (q, k))
    lam, mult = _positive(option, "option", (2,))
    base = 1. if base_relative is None else _positive(base_relative, "base_relative", (k,))
    rel = 1. if relative is None else _positive(relative, "relative", (q, k))
    w, b = _finite(coef, "coef"), _finite(bias, "bias")
    if w.shape != (d + q, k) or b.shape != (k,):
        raise ValueError("Invalid coefficient or bias shape")
    old, new = w[:d], w[d:]
    active = np.ptp(z, axis=0) > 0
    if np.any(new[~allowed]) or np.any(new[~active]) or np.any(old[np.ptp(x, axis=0) == 0]):
        raise ValueError("Nonzero forbidden or constant coefficient")
    mean, mu, prior = x.mean(0), z.mean(0), y.mean(0)
    u, v = x - mean, z - mu
    err = u @ old + v @ new - (y - prior)
    intercept = mean @ old + mu @ new + b - prior
    base_error = u.T @ err + lam * base * old
    error = max(np.abs(intercept).max(), np.abs(base_error).max())
    if active.any():
        scale = 0.1 / z[:, active].std(0)[:, None]
        added = scale * (v[:, active].T @ err) + (lam * mult * rel * new)[active] / scale
        error = max(error, np.abs(added[allowed[active]]).max(initial=0.))
    if not np.isfinite(error):
        raise ValueError("Non-finite normal-equation residual")
    return float(error)
