"""Independent AC normal equations on raw training rows. No factorization or refit."""

import numpy as np

from .constraint import GRID
from .subspace_check import MI, SH, Z, _array, _max_abs


WIDTHS = dict(AC=960, ACshift=960, ACabs=960, ACrms=960, ACraw=960, ACdiag=384, ACcross=576, ACoff=0)


def verify(t, f, z, h, y, blocks, heads):
    """Check every allowed coordinate in scaled units and every excluded coordinate exactly."""
    if (set(heads) != set(WIDTHS) or set(blocks) != set(WIDTHS) or not len(y)
            or list(GRID) != [(a, b) for a in (1, 10, 100) for b in (1, 10)]):
        raise ValueError("Incomplete AC replay or grid")
    n = len(y)
    y = _array(y, (n, 5), "targets")
    prior = y.mean(0)
    old = [_array(a, (n, w), k) for a, w, k in
           ((t, 1895, "T"), (f, 408, "F"), (z, 408, "Z"), (h, 639, "Irel"))]
    # Keep each arm in inference order. Recompute from training rows, independently
    # of the compact Gram indices, shared Schur complements, and back-substitution.
    output = np.tile(np.arange(5), 6)
    lam, mult = np.repeat(np.asarray(GRID), 5, axis=0).T
    base = lam*np.where(SH[output], 10., 1.)
    mean_error = ridge_error = 0.
    for name, size in WIDTHS.items():
        added = _array(blocks[name], (n, size), name)
        w, b = heads[name]
        w = np.hstack(_array(w, (6, 3350+size, 5), name+" weights"))
        b = _array(b, (6, 5), name+" offsets").ravel()
        x = np.column_stack((*old[:3], added, old[3]))
        fixed = np.ptp(x, axis=0) == 0
        if (w[Z, output == MI].any() or w[2711:-639, output != MI].any()
                or w[-288:, ~SH[output]].any() or w[fixed].any()):
            raise ValueError("Nonzero forbidden or constant AC coefficient in "+name)
        center = x.mean(0)
        center[fixed] = x[0, fixed]
        x -= center
        offset = center @ w + b - prior[output]
        score = x @ w
        mean_error = max(mean_error, _max_abs((offset, score.mean(0)+offset)))
        if not mean_error < 2e-10:
            raise ValueError("AC mean mismatch in "+name)
        residual = score - (y-prior)[:, output]
        normal = x.T @ residual
        normal[:-639] += base*w[:-639]
        # Raw Irel weights include the scale s. Check Xs' residual + lambda*m*w/s.
        s = .1/np.where(fixed[-639:], 1., x[:, -639:].std(0))[:, None]
        normal[-639:] = normal[-639:]*s + (lam*mult)*w[-639:]/s
        normal[Z, output == MI] = 0.
        normal[2711:-639, output != MI] = 0.
        normal[-288:, ~SH[output]] = 0.
        ridge_error = max(ridge_error, _max_abs(normal))
        if not ridge_error < 1e-7:
            raise ValueError("AC normal equation mismatch in "+name)
        del x
    return dict(mean=float(mean_error), ridge=float(ridge_error))
