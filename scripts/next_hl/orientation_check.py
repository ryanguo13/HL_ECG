"""Independent AE normal equations on the original rows and physical column order."""

import numpy as np

from .constraint import GRID
from .subspace_check import MI, SH, Z, _array, _max_abs


WIDTHS = dict(AE=1584, AEamp=1584, AEsort=1584, AEpool=1584, AEsym=792, AEskew=792, AEoff=0)
AC = slice(2711, 3671)


def _centered(x):
    fixed = np.ptp(x, axis=0) == 0
    center = x.mean(0)
    center[fixed] = x[0, fixed]
    x -= center
    return center, fixed


def verify(t, f, z, ac, h, y, blocks, heads):
    """Check every fitted coordinate without using the solver or its Gram matrices."""
    if (set(heads) != set(WIDTHS) or set(blocks) != set(WIDTHS) or not len(y)
            or list(GRID) != [(a, b) for a in (1, 10, 100) for b in (1, 10)]):
        raise ValueError("Incomplete AE replay or grid")
    n = len(y)
    y = _array(y, (n, 5), "targets")
    prior = y.mean(0)
    x = np.column_stack([_array(a, (n, width), name) for a, width, name in
                         ((t, 1895, "T"), (f, 408, "F"), (z, 408, "Z"), (ac, 960, "AC"), (h, 639, "Irel"))])
    center, fixed = _centered(x)
    output = np.tile(np.arange(5), 6)
    lam, mult = np.repeat(np.asarray(GRID), 5, axis=0).T
    mi, sh = output == MI, SH[output]
    penalty = lam*np.where(sh, 10., 1.)
    scale = .1/np.where(fixed[-639:], 1., x[:, -639:].std(0))[:, None]
    mean_error = ridge_error = 0.
    for name, width in WIDTHS.items():
        added = _array(blocks[name], (n, width), name).copy()
        mu, inactive = _centered(added)
        w, b = heads[name]
        w = np.hstack(_array(w, (6, 4310+width, 5), name+" weights"))
        b = _array(b, (6, 5), name+" intercept").ravel()
        old = np.vstack((w[:3671], w[-639:]))
        new = w[3671:-639]
        if (old[Z, mi].any() or old[AC, ~mi].any() or new[:, ~sh].any() or old[-288:, ~sh].any()
                or old[fixed].any() or new[inactive].any()):
            raise ValueError("Nonzero forbidden or constant AE coefficient in "+name)
        offset = center @ old + mu @ new + b - prior[output]
        scores = x @ old
        scores[:, sh] += added @ new[:, sh]
        mean_error = max(mean_error, _max_abs((offset, scores.mean(0)+offset)))
        if not mean_error < 2e-10:
            raise ValueError("AE training mean mismatch in "+name)
        residual = scores - (y-prior)[:, output]
        normal = x.T @ residual
        normal[:-639] += penalty*old[:-639]
        normal[-639:] = normal[-639:]*scale + (lam*mult)*old[-639:]/scale
        normal[Z, mi] = 0.
        normal[AC, ~mi] = 0.
        normal[-288:, ~sh] = 0.
        extra = added.T @ residual[:, sh] + penalty[sh]*new[:, sh]
        ridge_error = max(ridge_error, _max_abs(normal), _max_abs(extra))
        if not ridge_error < 1e-7:
            raise ValueError("AE normal equation mismatch in "+name)
        del added
    return dict(mean=float(mean_error), ridge=float(ridge_error))
