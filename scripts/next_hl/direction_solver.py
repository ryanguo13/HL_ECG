"""AB ridge paths. Eliminate only common columns within this training partition."""

import numpy as np
from scipy.linalg import cho_solve

from .constraint import GRID
from .masked_ridge import _factor, _finite


NAMES = ("AB", "ABalt", "ABabs", "ABmean", "ABpool", "ABq", "ABs", "ABoff")
LAYOUT = {k: slice(i*408, (i+1)*408) for i, k in enumerate(NAMES[:5])}
LAYOUT.update(ABq=slice(0, 24), ABs=slice(24, 408), ABoff=slice(0, 0))
Z, H = slice(2303, 2711), slice(2711, 3350)
MI = 1


def _array(x, shape, key):
    a = _finite(x, key)
    if a.shape != shape:
        raise ValueError(f"Invalid {key} shape: expected {shape}")
    return a


def validate(blocks, n):
    if set(blocks) != set(NAMES):
        raise ValueError("Incomplete AB design")
    for name, sl in LAYOUT.items():
        _array(blocks[name], (n, sl.stop - sl.start), name)
    if not all(np.array_equal(blocks[k], blocks["AB"][:, LAYOUT[k]]) for k in ("ABq", "ABs")):
        raise ValueError("AB deletion changed the retained columns")


def _center(x):
    mean = x.mean(0)
    fixed = np.ptp(x, axis=0) == 0
    mean[fixed] = x[0, fixed]
    x -= mean
    return mean, ~fixed


def _extend(gram, right, cross, bridge, base, lam):
    """Back-substitute an unscaled block after eliminating T, F and visible H."""
    if not len(gram):
        return base, right
    schur = gram - cross.T @ bridge
    part = _factor((schur + schur.T) / 2, lam)
    added = cho_solve(part, right - cross.T @ base, check_finite=False)
    return base - bridge @ added, added


def solve(t, f, z, h, y, blocks):
    """Return all six original-unit heads per arm in T, F, Z, direction, Irel order."""
    n = len(y)
    if not n:
        raise ValueError("Empty training partition")
    y = _array(y, (n, 5), "targets")
    validate(blocks, n)
    x = np.column_stack([_array(a, (n, width), label) for a, width, label in
                         ((t, 1895, "T"), (f, 408, "F"), (z, 408, "Z"), (h, 639, "Irel"))])
    d = np.column_stack([blocks[k] for k in NAMES[:5]]).astype(np.float64, copy=False)
    mean, active = _center(x)
    mu, _ = _center(d)
    scale = np.ones(x.shape[1])
    use = active[H]
    scale[H] = np.divide(.1, x[:, H].std(0), out=np.zeros(639), where=use)
    x[:, H] *= scale[H]
    prior = y.mean(0)
    target = y - prior
    gram, rhs = x.T @ x, x.T @ target
    cross, extra = x.T @ d, d.T @ target[:, MI]
    del x
    # No pair of different direction blocks ever enters the same system.
    small = {k: d[:, sl].T @ d[:, sl] for k, sl in list(LAYOUT.items())[:5]}
    small.update({k: small["AB"][LAYOUT[k], LAYOUT[k]] for k in NAMES[5:]})
    del d
    common = np.zeros((len(GRID), 3350, 5))
    mi = {k: np.zeros((len(GRID), 3350 + sl.stop - sl.start)) for k, sl in LAYOUT.items()}
    for g, (lam, mult) in enumerate(GRID):
        for outputs, limit, penalty in (((0, 3), 351, lam), ((2, 4), 639, 10*lam)):
            # NORM and CD share the T/F/H elimination with MI. They append Z,
            # while MI independently appends each registered direction block.
            idx = np.r_[:Z.start, H.start:H.start+limit]
            idx = idx[active[idx]]
            diagonal = np.where(idx < Z.start, penalty, lam * mult)
            factor = _factor(gram[np.ix_(idx, idx)], diagonal)
            base = cho_solve(factor, rhs[idx], check_finite=False)
            zx = gram[idx, Z]
            old, added = _extend(gram[Z, Z], rhs[Z][:, outputs], zx,
                                 cho_solve(factor, zx, check_finite=False), base[:, outputs], penalty)
            common[g][np.ix_(idx, outputs)] = scale[idx, None] * old
            common[g, Z][:, outputs] = added
            if limit != 351:
                continue
            cx = cross[idx]
            via = cho_solve(factor, cx, check_finite=False)
            for name, sl in LAYOUT.items():
                old, added = _extend(small[name], extra[sl], cx[:, sl], via[:, sl], base[:, MI], lam)
                offset = len(added)
                mi[name][g, np.where(idx < H.start, idx, idx + offset)] = scale[idx] * old
                mi[name][g, H.start:H.start+offset] = added
    heads = {}
    for name, sl in LAYOUT.items():
        width = sl.stop - sl.start
        w = np.concatenate((common[:, :H.start], np.zeros((len(GRID), width, 5)), common[:, H]), axis=1)
        w[:, :, MI] = mi[name]
        bias = prior - np.r_[mean[:H.start], mu[sl], mean[H]] @ w
        if not np.isfinite(w).all() or not np.isfinite(bias).all():
            raise ValueError("Non-finite AB ridge solution")
        heads[name] = w, bias
    return heads
