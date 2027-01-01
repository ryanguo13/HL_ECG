"""Partition-local AE ridge paths. Eliminate shared coordinates before each deletion."""

import numpy as np
from scipy.linalg import cho_solve

from .constraint import GRID
from .direction_solver import H, MI, Z, _array, _center, _extend
from .masked_ridge import _factor


FULL = ("AE", "AEamp", "AEsort", "AEpool")
LAYOUT = {k: np.arange(1584) for k in FULL}
LAYOUT.update(AEsym=np.arange(792), AEskew=np.arange(792, 1584), AEoff=np.arange(0))
NAMES = tuple(LAYOUT)
SH = [2, 4]
FIRST = 2711 + 960  # First AE coordinate in the exported head.


def validate(blocks, n):
    """The two deletions retain the original halves without any scale change."""
    if set(blocks) != set(NAMES):
        raise ValueError("Incomplete AE design")
    b = {k: _array(blocks[k], (n, len(cols)), k) for k, cols in LAYOUT.items()}
    if not (np.array_equal(b["AEsym"], b["AE"][:, :792])
            and np.array_equal(b["AEskew"], b["AE"][:, 792:])):
        raise ValueError("AE deletion changed a shared column")
    return tuple(b[k] for k in FULL)


def _extra(x, y, block):
    """Only cross a new block with the old coordinates available to STTC and HYP."""
    a = block.copy()
    center, active = _center(a)
    if not active.all():
        a = a[:, active]
    return center, active, a.T @ a, a.T @ y, x.T @ a


def _other_outputs(gram, rhs, active, compact, scale, lam, mult):
    """NORM/CD extend T,F,H[:351] by Z. MI extends the same prefix by AC instead."""
    prefix = np.r_[:Z.start, H.start:H.start+351]
    prefix = prefix[active[prefix]]
    ix = compact[prefix]
    factor = _factor(gram[np.ix_(ix, ix)], np.where(prefix < H.start, lam, lam*mult))
    base = cho_solve(factor, rhs[ix], check_finite=False)
    result = np.zeros((len(active), 5))
    for extra, outputs in ((np.arange(Z.start, Z.stop), [0, 3]),
                           (np.arange(H.stop, len(active)), [MI])):
        extra = extra[active[extra]]
        j = compact[extra]
        cross = gram[np.ix_(ix, j)]
        bridge = cho_solve(factor, cross, check_finite=False)
        old, new = _extend(gram[np.ix_(j, j)], rhs[np.ix_(j, outputs)], cross, bridge,
                           base[:, outputs], lam)
        result[np.ix_(prefix, outputs)] = scale[prefix, None]*old
        result[np.ix_(extra, outputs)] = new
    return result


def _extensions(name, stats, factor, base, penalty):
    """The deletion systems are principal submatrices of the full Schur complement."""
    _, active, gram, rhs, cross = stats
    bridge = cho_solve(factor, cross, check_finite=False)
    schur = gram - cross.T @ bridge
    schur = (schur+schur.T)/2
    right = rhs - cross.T @ base
    compact = active.cumsum()-1
    for key in ((name, "AEsym", "AEskew") if name == "AE" else (name,)):
        cols = LAYOUT[key]
        use = np.flatnonzero(active[cols])
        j = compact[cols[use]]
        if not len(j):
            yield key, use, base, np.empty((0, 2))
            continue
        sub = _factor(schur[np.ix_(j, j)], penalty)
        suffix = cho_solve(sub, right[j], check_finite=False)
        prefix = base - (bridge if len(j) == len(right) else bridge[:, j]) @ suffix
        yield key, use, prefix, suffix


def solve(t, f, z, ac, h, y, blocks):
    """Fit all heads from training observations alone. Return T,F,Z,AC,AE,Irel units."""
    n = len(y)
    if not n:
        raise ValueError("Empty AE training partition")
    y = _array(y, (n, 5), "targets")
    prior = y.mean(0)
    # Internally H precedes AC so the entire SH prefix stays contiguous.
    x = np.column_stack([_array(a, (n, width), name) for a, width, name in
                         ((t, 1895, "T"), (f, 408, "F"), (z, 408, "Z"), (h, 639, "Irel"), (ac, 960, "AC"))])
    mean, active = _center(x)
    scale = np.ones(len(mean))
    scale[H] = np.divide(.1, x[:, H].std(0), out=np.zeros(639), where=active[H])
    x[:, H] *= scale[H]
    if not active.all():
        x = x[:, active]
    gram, rhs = x.T @ x, x.T @ (y-prior)
    compact = active.cumsum()-1
    shared = np.flatnonzero(active[:H.stop])
    m = len(shared)
    # Different complete arms never co-occur. Avoid their mutual Gram matrices.
    stats = {k: _extra(x[:, :m], (y-prior)[:, SH], a)
             for k, a in zip(FULL, validate(blocks, n), strict=True)}
    del x
    weights = {k: np.zeros((len(GRID), len(mean)+len(cols), 5)) for k, cols in LAYOUT.items()}
    positions = {k: np.r_[:H.start, FIRST+len(cols):FIRST+len(cols)+639, H.start:FIRST]
                 for k, cols in LAYOUT.items()}
    for g, (lam, mult) in enumerate(GRID):
        common = _other_outputs(gram, rhs, active, compact, scale, lam, mult)
        for k, w in weights.items():
            w[g, positions[k]] = common
        factor = _factor(gram[:m, :m], np.where(shared < H.start, 10*lam, lam*mult))
        base = cho_solve(factor, rhs[:m, SH], check_finite=False)
        weights["AEoff"][g][np.ix_(positions["AEoff"][shared], SH)] = scale[shared, None]*base
        for name in FULL:
            for key, use, prefix, suffix in _extensions(name, stats[name], factor, base, 10*lam):
                w = weights[key][g]
                w[np.ix_(positions[key][shared], SH)] = scale[shared, None]*prefix
                w[np.ix_(FIRST+use, SH)] = suffix
        del factor
    heads = {}
    for k, w in weights.items():
        extra_mean = stats[k if k in FULL else "AE"][0][LAYOUT[k]]
        center = np.r_[mean[:H.start], mean[H.stop:], extra_mean, mean[H]]
        bias = prior - center @ w
        if not np.isfinite(w).all() or not np.isfinite(bias).all():
            raise ValueError("Non-finite AE solution")
        heads[k] = w, bias
    return heads
