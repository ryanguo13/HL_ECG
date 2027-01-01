"""Partition-local AG ridge paths with independent Q and R deletion systems."""

import numpy as np
from scipy.linalg import cho_solve

from .constraint import GRID
from .direction_solver import H, _array, _center
from .masked_ridge import _factor
from .orientation_solver import FIRST, SH, _extra, _other_outputs


FULL = ("AG", "AGturn", "AGiso", "AGrank")
LAYOUT = {name: np.arange(336) for name in FULL}
LAYOUT.update(AGq=np.arange(192), AGr=np.arange(192, 336), AGoff=np.arange(0))
NAMES = tuple(LAYOUT)


def validate(blocks, n):
    if set(blocks) != set(NAMES):
        raise ValueError("Incomplete AG design")
    arrays = {k: _array(blocks[k], (n, len(cols)), k) for k, cols in LAYOUT.items()}
    q, r = arrays["AG"][:, :192], arrays["AG"][:, 192:]
    if not np.array_equal(arrays["AGq"], q) or not np.array_equal(arrays["AGr"], r):
        raise ValueError("Changed shared AG coordinates")
    return tuple(arrays[k] for k in FULL)


def _extensions(arm, stats, factor, base, penalty):
    """Eliminate the common STTC/HYP columns once for each full design."""
    _, active, gram, rhs, cross = stats
    bridge = cho_solve(factor, cross, check_finite=False)
    schur = gram - cross.T @ bridge
    schur = (schur + schur.T)/2
    right = rhs - cross.T @ base
    compact = active.cumsum()-1
    for key in (("AG", "AGq", "AGr") if arm == "AG" else (arm,)):
        cols = LAYOUT[key]
        use = np.flatnonzero(active[cols])
        j = compact[cols[use]]
        if not len(j):
            yield key, use, base, np.empty((0, 2))
            continue
        # A principal submatrix solves the deletion with all retained weights free.
        full = len(j) == len(right)
        sub = _factor(schur if full else schur[np.ix_(j, j)], penalty)
        extra = cho_solve(sub, right[j], check_finite=False)
        yield key, use, base - (bridge if full else bridge[:, j]) @ extra, extra


def solve(t, f, z, ac, h, y, blocks):
    """Fit the six registered cells from training rows only. Export original units."""
    n = len(y)
    if not n:
        raise ValueError("Empty AG training partition")
    y = _array(y, (n, 5), "targets")
    prior = y.mean(0)
    target = y - prior
    # Internal T,F,Z,Irel,AC order leaves all STTC/HYP columns in one prefix.
    x = np.column_stack([_array(a, (n, width), name) for a, width, name in
                         ((t, 1895, "T"), (f, 408, "F"), (z, 408, "Z"), (h, 639, "Irel"), (ac, 960, "AC"))])
    mean, active = _center(x)
    scale = np.ones(len(mean))
    scale[H] = np.divide(.1, x[:, H].std(0), out=np.zeros(639), where=active[H])
    x[:, H] *= scale[H]
    if not active.all():
        x = x[:, active]
    gram, rhs = x.T @ x, x.T @ target
    shared = np.flatnonzero(active[:H.stop])
    count = len(shared)
    stats = {k: _extra(x[:, :count], target[:, SH], a)
             for k, a in zip(FULL, validate(blocks, n), strict=True)}
    del x
    compact = active.cumsum()-1
    weights = {k: np.zeros((len(GRID), len(mean)+len(cols), 5)) for k, cols in LAYOUT.items()}
    # Restore the physical order T,F,Z,AC,Q/R,Irel for every output and deletion.
    positions = {k: np.r_[:H.start, FIRST+len(cols):FIRST+len(cols)+639, H.start:FIRST]
                 for k, cols in LAYOUT.items()}
    for g, (lam, mult) in enumerate(GRID):
        other = _other_outputs(gram, rhs, active, compact, scale, lam, mult)
        for k, w in weights.items():
            w[g, positions[k]] = other
        penalty = np.where(shared < H.start, 10*lam, lam*mult)
        factor = _factor(gram[:count, :count], penalty)
        base = cho_solve(factor, rhs[:count, SH], check_finite=False)
        weights["AGoff"][g][np.ix_(positions["AGoff"][shared], SH)] = scale[shared, None]*base
        for arm in FULL:
            for key, use, prefix, extra in _extensions(arm, stats[arm], factor, base, 10*lam):
                w = weights[key][g]
                w[np.ix_(positions[key][shared], SH)] = scale[shared, None]*prefix
                w[np.ix_(FIRST+use, SH)] = extra
        del factor
    heads = {}
    for k, w in weights.items():
        extra_mean = stats[k if k in FULL else "AG"][0][LAYOUT[k]]
        center = np.r_[mean[:H.start], mean[H.stop:], extra_mean, mean[H]]
        bias = prior - center @ w
        if not np.isfinite(w).all() or not np.isfinite(bias).all():
            raise ValueError("Non-finite AG solution")
        heads[k] = w, bias
    return heads
