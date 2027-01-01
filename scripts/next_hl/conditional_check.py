"""Independent full-grid AD normal equations, evaluated on original training rows."""

import numpy as np

from .constraint import GRID
from .subspace_check import MI, SH, Z, _array, _max_abs


WIDTHS = dict(AD=1536, ADshift=1536, ADdup=1536, ADmean=960, ADcov=960, ADnoD=1152, ADoff=0)


def _centered(x):
    fixed = np.ptp(x, axis=0) == 0
    center = x.mean(0)
    center[fixed] = x[0, fixed]
    x -= center
    return center, fixed


def verify(t, f, z, h, y, blocks, heads):
    """Check all old coordinates and each physical MI column, including both ADdup copies."""
    if (set(heads) != set(WIDTHS) or set(blocks) != set(WIDTHS) or not len(y)
            or list(GRID) != [(a, b) for a in (1, 10, 100) for b in (1, 10)]):
        raise ValueError("Incomplete AD replay or grid")
    n = len(y)
    y = _array(y, (n, 5), "targets")
    prior = y.mean(0)
    x = np.column_stack([_array(a, (n, w), k) for a, w, k in
                         ((t, 1895, "T"), (f, 408, "F"), (z, 408, "Z"), (h, 639, "Irel"))])
    center, fixed = _centered(x)
    output = np.tile(np.arange(5), 6)
    lam, mult = np.repeat(np.asarray(GRID), 5, axis=0).T
    mi = output == MI
    penalty = lam * np.where(SH[output], 10., 1.)
    scale = .1 / np.where(fixed[-639:], 1., x[:, -639:].std(0))[:, None]
    mean_error = ridge_error = 0.
    for name, width in WIDTHS.items():
        added = _array(blocks[name], (n, width), name).copy()
        mu, inactive = _centered(added)
        w, b = heads[name]
        w = np.hstack(_array(w, (6, 3350+width, 5), name+" weights"))
        b = _array(b, (6, 5), name+" intercept").ravel()
        old = np.vstack((w[:2711], w[-639:]))
        new = w[2711:-639]
        if (old[Z, mi].any() or new[:, ~mi].any() or old[-288:, ~SH[output]].any()
                or old[fixed].any() or new[inactive].any()):
            raise ValueError("Nonzero forbidden or constant AD coefficient in "+name)
        offset = center @ old + mu @ new + b - prior[output]
        scores = x @ old
        scores[:, mi] += added @ new[:, mi]
        mean_error = max(mean_error, _max_abs((offset, scores.mean(0)+offset)))
        if not mean_error < 2e-10:
            raise ValueError("AD training mean mismatch in "+name)
        residual = scores - (y-prior)[:, output]
        normal = x.T @ residual
        normal[:-639] += penalty*old[:-639]
        normal[-639:] = normal[-639:]*scale + (lam*mult)*old[-639:]/scale
        normal[Z, mi] = 0.
        normal[-288:, ~SH[output]] = 0.
        extra = added.T @ residual[:, mi] + lam[mi]*new[:, mi]
        ridge_error = max(ridge_error, _max_abs(normal), _max_abs(extra))
        if not ridge_error < 1e-7:
            raise ValueError("AD normal equation mismatch in "+name)
        del added
    return dict(mean=float(mean_error), ridge=float(ridge_error))
