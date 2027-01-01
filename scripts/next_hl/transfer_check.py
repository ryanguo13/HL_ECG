"""Check AG's masked normal equations directly on physical training rows."""

import numpy as np

from .constraint import GRID
from .orientation_check import _centered
from .subspace_check import MI, SH, Z, _array, _max_abs


WIDTHS = dict(AG=336, AGturn=336, AGiso=336, AGrank=336, AGq=192, AGr=144, AGoff=0)
AC = slice(2711, 3671)


def verify(t, f, z, ac, h, y, blocks, heads):
    """Audit all six cells and five outputs without solver factors or scaled matrices."""
    n = len(y)
    if (not n or set(heads) != set(WIDTHS) or set(blocks) != set(WIDTHS)
            or list(GRID) != [(a, b) for a in (1, 10, 100) for b in (1, 10)]):
        raise ValueError("Incomplete AG replay or grid")
    if not np.array_equal(np.column_stack((blocks["AGq"], blocks["AGr"])), blocks["AG"]):
        raise ValueError("AG deletion changed Q or R")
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
            raise ValueError("Nonzero forbidden or constant AG coefficient in "+name)
        offset = center @ old + mu @ new + b - prior[output]
        scores = x @ old
        scores[:, sh] += added @ new[:, sh]
        error = _max_abs((offset, scores.mean(0)+offset))
        if not error < 2e-10:
            raise ValueError("AG training mean mismatch in "+name)
        mean_error = max(mean_error, error)
        residual = scores - (y-prior)[:, output]
        normal = x.T @ residual
        normal[:-639] += penalty*old[:-639]
        # Original-unit Irel coefficients equal the standardized ones times scale.
        normal[-639:] = normal[-639:]*scale + (lam*mult)*old[-639:]/scale
        normal[Z, mi] = 0.
        normal[AC, ~mi] = 0.
        normal[-288:, ~sh] = 0.
        extra = added.T @ residual[:, sh] + penalty[sh]*new[:, sh]
        if not (_max_abs(normal) < 1e-7 and _max_abs(extra) < 1e-7):
            raise ValueError("AG normal equation mismatch in "+name)
        ridge_error = max(ridge_error, _max_abs(normal), _max_abs(extra))
        del added
    return dict(mean=float(mean_error), ridge=float(ridge_error))
