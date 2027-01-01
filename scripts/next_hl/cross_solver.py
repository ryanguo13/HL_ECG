"""Partition-local ridge for AC. Only the union of unique columns enters the Gram matrix."""

import numpy as np
from scipy.linalg import cho_solve

from .constraint import GRID
from .direction_solver import H, MI, Z, _array, _center, _extend
from .masked_ridge import _factor


# The common prefix for the solve is [T,F,Z,Irel]. Only MI can see the suffix.
D, D0, C, SHIFT, ABS, RMS = np.split(np.arange(H.stop, H.stop+3072), [384, 768, 1344, 1920, 2496])
LAYOUT = dict(AC=np.r_[D, C], ACshift=np.r_[D, SHIFT], ACabs=np.r_[D, ABS], ACrms=np.r_[D, RMS],
              ACraw=np.r_[D0, C], ACdiag=D, ACcross=C, ACoff=C[:0])
NAMES = tuple(LAYOUT)


def validate(blocks, n):
    """Return the unique input arrays in Gram order. Shared coordinates must match exactly."""
    if set(blocks) != set(NAMES):
        raise ValueError("Incomplete AC design")
    b = {k: _array(blocks[k], (n, len(cols)), k) for k, cols in LAYOUT.items()}
    diag, raw, cross = b["ACdiag"], b["ACraw"][:, :384], b["ACcross"]
    if (any(not np.array_equal(b[k][:, :384], diag) for k in NAMES[:4])
            or any(not np.array_equal(b[k][:, 384:], cross) for k in ("AC", "ACraw"))):
        raise ValueError("AC shared blocks or deletion changed")
    by_axis = raw.reshape(n, 24, 16)
    if not np.allclose(diag, (by_axis-by_axis.mean(2, keepdims=True)).reshape(n, 384),
                       rtol=0, atol=2e-10):
        raise ValueError("AC diagonal contrast does not match D0")
    return diag, raw, cross, *(b[k][:, 384:] for k in NAMES[1:4])


def _system(x, y):
    mean, active = _center(x)
    scale = np.ones(len(mean))
    scale[H] = np.divide(.1, x[:, H].std(0), out=np.zeros(639), where=active[H])
    x[:, H] *= scale[H]
    # Preserve full indices for mapping back to the original column order.
    if not active.all():
        x = x[:, active]
    return mean, scale, active, x.T @ x, x.T @ (y-y.mean(0))


def solve(t, f, z, h, y, blocks):
    """One five-output head per arm and grid point in original T,F,Z,AC,Irel units."""
    n = len(y)
    if not n:
        raise ValueError("Empty AC training partition")
    y = _array(y, (n, 5), "targets")
    old = [_array(a, (n, w), k) for a, w, k in
           ((t, 1895, "T"), (f, 408, "F"), (z, 408, "Z"), (h, 639, "Irel"))]
    mean, scale, active, gram, rhs = _system(np.column_stack((*old, *validate(blocks, n))), y)
    compact = active.cumsum()-1
    common = np.zeros((len(GRID), H.stop, 5))
    heads = {k: np.zeros((len(GRID), H.stop+len(cols), 5)) for k, cols in LAYOUT.items()}
    # NORM and CD extend the MI base with Z. STTC and HYP see all the old columns.
    prefix = np.r_[:Z.start, H.start:H.start+351]
    prefix = prefix[active[prefix]]
    rest = np.r_[Z.start:Z.stop, H.stop:len(mean)]
    rest = rest[active[rest]]
    pos = np.full(len(mean), -1)
    pos[rest] = np.arange(len(rest))
    ix, rx = compact[prefix], compact[rest]
    off_diag = gram[np.ix_(ix, rx)]
    shared = np.flatnonzero(active[:H.stop])
    sh = compact[shared]
    zcols = np.arange(Z.start, Z.stop)[active[Z]]
    for g, (lam, mult) in enumerate(GRID):
        penalty = np.where(shared < H.start, 10*lam, lam*mult)
        pair = _factor(gram[np.ix_(sh, sh)], penalty)
        common[g][np.ix_(shared, [2, 4])] = scale[shared, None] * cho_solve(
            pair, rhs[np.ix_(sh, [2, 4])], check_finite=False)

        penalty = np.where(prefix < H.start, lam, lam*mult)
        factor = _factor(gram[np.ix_(ix, ix)], penalty)
        base = cho_solve(factor, rhs[ix], check_finite=False)
        bridge = cho_solve(factor, off_diag, check_finite=False)

        def extend(cols, outputs):
            u, j = compact[cols], pos[cols]
            return _extend(gram[np.ix_(u, u)], rhs[u][:, outputs], off_diag[:, j],
                           bridge[:, j], base[:, outputs], lam)

        old_w, wz = extend(zcols, [0, 3])
        common[g][np.ix_(prefix, [0, 3])] = scale[prefix, None] * old_w
        common[g][np.ix_(zcols, [0, 3])] = wz
        for name, cols in LAYOUT.items():
            used = active[cols]
            old_w, added = extend(cols[used], MI)
            w = heads[name][g, :, MI]
            w[np.where(prefix < H.start, prefix, prefix+len(cols))] = scale[prefix]*old_w
            w[H.start+np.flatnonzero(used)] = added
    for name, cols in LAYOUT.items():
        w = heads[name]
        for j in (0, 2, 3, 4):
            w[:, :H.start, j] = common[:, :H.start, j]
            w[:, -639:, j] = common[:, H, j]
        bias = y.mean(0) - np.r_[mean[:H.start], mean[cols], mean[H]] @ w
        if not np.isfinite(w).all() or not np.isfinite(bias).all():
            raise ValueError("Non-finite AC solution")
        heads[name] = w, bias
    return heads
