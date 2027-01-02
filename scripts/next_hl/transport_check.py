"""Verify AN in physical units without the solver's factors, layout or statistics."""

import numpy as np

from .constraint import GRID
from .orientation_check import _centered
from .subspace_check import MI, SH, Z, _array, _max_abs


WIDTHS = dict(AN=672, ANturn=672, ANflat=672, ANbase=336, ANq=528, ANr=480, ANoff=0)
AC = slice(2711, 3671)
CELLS = [(a, b) for a in (1, 10, 100) for b in (1, 10)]


def selection(paths, targets):
    """Recompute the inner choice by counting pairs, independently of rankdata.

    Each group has its own denominators. Only the winning cell is pooled
    across the four validation groups to estimate the calibration parameters.
    """
    if len(paths) != 4 or len(targets) != 4 or list(GRID) != CELLS:
        raise ValueError("Incomplete AN inner selection")
    auc = np.empty((4, 6, 5))
    for i, (scores, y) in enumerate(zip(paths, targets, strict=True)):
        y = _array(y, (len(y), 5), "inner labels")
        scores = _array(scores, (6, len(y), 5), "inner grid")
        if not np.isin(y, [0., 1.]).all():
            raise ValueError("Non-binary AN inner labels")
        for j, positive in enumerate(y.T.astype(bool)):
            if not positive.any() or positive.all():
                raise ValueError("Missing class in AN inner selection")
            for g, row in enumerate(scores[:, :, j]):
                neg, pos = np.sort(row[~positive]), row[positive]
                twice_wins = neg.searchsorted(pos, "left") + neg.searchsorted(pos, "right")
                auc[i, g, j] = twice_wins.sum() / (2 * len(neg) * len(pos))
    means = auc.mean(axis=2).mean(axis=0)
    best = max(range(6), key=lambda g: (means[g], *CELLS[g]))
    raw = np.vstack([s[best] for s in paths])
    labels = np.vstack(targets).astype(bool)
    slope, offset = np.empty((2, 5))
    for j, positive in enumerate(labels.T):
        pos, neg = raw[positive, j], raw[~positive, j]
        hi, lo = pos.mean(), neg.mean()
        variance = (np.sum((pos-hi)**2) + np.sum((neg-lo)**2)) / (len(raw)-2)
        slope[j] = (hi-lo) / max(variance, 1e-12)
        offset[j] = np.log((len(pos)+.5)/(len(neg)+.5)) - slope[j]*(hi+lo)/2
    if np.any(slope <= 0) or not np.isfinite((slope, offset)).all():
        raise ValueError("Invalid AN monotone calibration")
    return best, slope, offset, means


def _duplicate(a, axis):
    """Replace only the new 336-column transport block by its two scaled copies."""
    head, w, tail = np.split(a, (4007, 4343), axis=axis)
    half = w/np.sqrt(2.)
    return np.concatenate((head, half, half, tail), axis=axis)


def duplicate(x, w, b, scores):
    """Check all AN outputs and cells with actual duplicated physical rows.

    The remaining columns and intercept are unchanged. Only the transport term of
    the penalty can differ. Check each output and the sum for each cell.
    """
    if (x.ndim != 2 or x.shape[1] != 4982 or not len(x) or w.shape != (6, 4982, 5)
            or b.shape != (6, 5) or scores.shape != (6, len(x), 5)):
        raise ValueError("Invalid AN duplicate dimensions")
    expanded = _duplicate(w, 1)
    weights = np.hstack(expanded)
    score_error = 0.
    for start in range(0, len(x), 1024):
        rows = slice(start, start+1024)
        raw = _duplicate(x[rows], 1) @ weights
        raw = raw.reshape(len(raw), 6, 5).transpose(1, 0, 2)+b[:, None, :]
        err = float(np.max(np.abs(raw-scores[:, rows])))
        if not err < 2e-10:
            raise ValueError("AN duplicate scores changed")
        score_error = max(score_error, err)
    penalty = np.asarray(GRID)[:, :1]*np.array([1., 1., 10., 1., 10.])

    def cost(a):
        per_output = penalty*np.sum(a[:, 4007:-639]**2, axis=1)
        return np.column_stack((per_output, per_output.sum(1)))

    penalty_error = float(np.max(np.abs(cost(expanded)-cost(w))))
    if not penalty_error < 2e-10:
        raise ValueError("AN duplicate penalty changed")
    return dict(duplicate_scores=score_error, duplicate_penalty=penalty_error)


def verify(t, f, z, ac, h, y, blocks, heads):
    """Audit all six cells and five outputs without solver factors or scaled matrices."""
    n = len(y)
    if not n or set(heads) != set(WIDTHS) or set(blocks) != set(WIDTHS) or list(GRID) != CELLS:
        raise ValueError("Incomplete AN replay or grid")
    arrays = {k: _array(blocks[k], (n, width), k) for k, width in WIDTHS.items()}
    for k in ("AN", "ANturn", "ANflat", "ANq", "ANr"):
        if not np.array_equal(arrays[k][:, :336], arrays["ANbase"]):
            raise ValueError("AL prefix changed in "+k)
    if not np.array_equal(np.column_stack((arrays["ANq"], arrays["ANr"][:, 336:])), arrays["AN"]):
        raise ValueError("AN deletion changed Q or R")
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
        added = arrays[name].copy()
        mu, inactive = _centered(added)
        w, b = heads[name]
        w = np.hstack(_array(w, (6, 4310+width, 5), name+" weights"))
        b = _array(b, (6, 5), name+" intercept").ravel()
        old = np.vstack((w[:3671], w[-639:]))
        new = w[3671:-639]
        if (old[Z, mi].any() or old[AC, ~mi].any() or new[:, ~sh].any() or old[-288:, ~sh].any()
                or old[fixed].any() or new[inactive].any()):
            raise ValueError("Nonzero forbidden or constant AN coefficient in "+name)
        offset = center @ old + mu @ new + b - prior[output]
        scores = x @ old
        scores[:, sh] += added @ new[:, sh]
        error = _max_abs((offset, scores.mean(0)+offset))
        if not error < 2e-10:
            raise ValueError("AN training mean mismatch in "+name)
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
            raise ValueError("AN normal equation mismatch in "+name)
        ridge_error = max(ridge_error, _max_abs(normal), _max_abs(extra))
        del added
    return dict(mean=float(mean_error), ridge=float(ridge_error))
