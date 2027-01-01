"""AD ridge paths. Share only within-partition Gram entries and common eliminations."""

import numpy as np
from scipy.linalg import cho_solve

from .constraint import GRID
from .cross_solver import _system
from .direction_solver import H, MI, Z, _array, _extend
from .masked_ridge import _factor


# The Gram matrix stores each unique column once. ADdup selects two distinct
# penalized coordinates for each copy, including two rows/columns in its solve.
D, U, V, SHIFT, COPY = np.split(np.arange(H.stop, H.stop + 384 + 4*576), [384, 960, 1536, 2112])
LAYOUT = dict(AD=np.r_[D, U, V], ADshift=np.r_[D, U, SHIFT], ADdup=np.r_[D, COPY, COPY],
              ADmean=np.r_[D, U], ADcov=np.r_[D, V], ADnoD=np.r_[U, V], ADoff=D[:0])
NAMES = tuple(LAYOUT)


def validate(blocks, n):
    """Check all retained columns and both halves of the matched-width control."""
    if set(blocks) != set(NAMES):
        raise ValueError("Incomplete AD design")
    b = {name: _array(blocks[name], (n, len(cols)), name) for name, cols in LAYOUT.items()}
    d, u, v = np.split(b["AD"], [384, 960], axis=1)
    copy = b["ADdup"][:, 384:960]
    if (any(not np.array_equal(b[name][:, :384], d) for name in ("ADshift", "ADdup", "ADmean", "ADcov"))
            or any(not np.array_equal(b[name][:, 384:960], u) for name in ("ADshift", "ADmean"))
            or not np.array_equal(b["ADcov"][:, 384:], v)
            or not np.array_equal(b["ADnoD"], b["AD"][:, 384:])
            or not np.array_equal(b["ADdup"][:, 960:], copy)):
        raise ValueError("AD shared block, deletion or duplicate changed")
    return d, u, v, b["ADshift"][:, 960:], copy


def solve(t, f, z, h, y, blocks):
    """Fit seven original-unit heads on a single training partition, without reference scores."""
    n = len(y)
    if not n:
        raise ValueError("Empty AD training partition")
    y = _array(y, (n, 5), "targets")
    old = [_array(a, (n, width), name) for a, width, name in
           ((t, 1895, "T"), (f, 408, "F"), (z, 408, "Z"), (h, 639, "Irel"))]
    mean, scale, active, gram, rhs = _system(np.column_stack((*old, *validate(blocks, n))), y)
    compact = active.cumsum() - 1
    all_old = np.flatnonzero(active[:H.stop])
    x = np.r_[:Z.start, H.start:H.start+351]
    x = x[active[x]]
    extras = np.r_[Z.start:Z.stop, H.stop:len(mean)]
    extras = extras[active[extras]]
    position = np.full(len(mean), -1)
    position[extras] = np.arange(len(extras))
    shared = compact[all_old]
    ix = compact[x]
    cross = gram[np.ix_(ix, compact[extras])]
    zcols = np.arange(Z.start, Z.stop)[active[Z]]
    common = np.zeros((len(GRID), H.stop, 5))
    weights = {k: np.zeros((len(GRID), H.stop + len(cols), 5)) for k, cols in LAYOUT.items()}
    for g, (lam, mult) in enumerate(GRID):
        # STTC and HYP see all Irel coordinates. MI, NORM and CD share the
        # smaller old-column system, with Z available only to NORM and CD.
        pair = _factor(gram[np.ix_(shared, shared)], np.where(all_old < H.start, 10*lam, lam*mult))
        common[g][np.ix_(all_old, [2, 4])] = scale[all_old, None] * cho_solve(
            pair, rhs[np.ix_(shared, [2, 4])], check_finite=False)
        del pair
        factor = _factor(gram[np.ix_(ix, ix)], np.where(x < H.start, lam, lam*mult))
        base = cho_solve(factor, rhs[ix], check_finite=False)
        bridge = cho_solve(factor, cross, check_finite=False)
        del factor

        def extend(cols, outputs):
            u, j = compact[cols], position[cols]
            return _extend(gram[np.ix_(u, u)], rhs[u][:, outputs], cross[:, j], bridge[:, j],
                           base[:, outputs], lam)

        prefix, suffix = extend(zcols, [0, 3])
        common[g][np.ix_(x, [0, 3])] = scale[x, None] * prefix
        common[g][np.ix_(zcols, [0, 3])] = suffix
        for name, cols in LAYOUT.items():
            use = active[cols]
            prefix, suffix = extend(cols[use], MI)
            w = weights[name][g, :, MI]
            w[np.where(x < H.start, x, x+len(cols))] = scale[x]*prefix
            w[H.start+np.flatnonzero(use)] = suffix
        del bridge
    heads = {}
    for name, cols in LAYOUT.items():
        w = weights[name]
        for j in (0, 2, 3, 4):
            w[:, :H.start, j] = common[:, :H.start, j]
            w[:, -639:, j] = common[:, H, j]
        bias = y.mean(0) - np.r_[mean[:H.start], mean[cols], mean[H]] @ w
        if not np.isfinite(w).all() or not np.isfinite(bias).all():
            raise ValueError("Non-finite AD solution")
        heads[name] = w, bias
    return heads
