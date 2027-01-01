"""Verify AK in physical units without the solver's factors, layout or statistics."""

import numpy as np

from . import transfer_check as equations


WIDTHS = dict(AK=336, AKshift=336, AKdiag=336, AKsame=336, AKq=192, AKr=144, AKoff=0)


def _duplicate(a, axis):
    """Replace only the physical 336-column W block by its two scaled copies."""
    head, w, tail = np.split(a, (3671, 4007), axis=axis)
    half = w/np.sqrt(2.)
    return np.concatenate((head, half, half, tail), axis=axis)


def duplicate(x, w, b, scores):
    """Check all AKsame outputs and cells with actual duplicated physical rows.

    The remaining columns and intercept are unchanged. Only the W term of
    the penalty can differ. Check each output and the sum for each cell.
    """
    if (x.ndim != 2 or x.shape[1] != 4646 or not len(x) or w.shape != (6, 4646, 5)
            or b.shape != (6, 5) or scores.shape != (6, len(x), 5)):
        raise ValueError("Invalid AKsame duplicate dimensions")
    expanded = _duplicate(w, 1)
    weights = np.hstack(expanded)
    score_error = 0.
    for start in range(0, len(x), 1024):
        rows = slice(start, start+1024)
        raw = _duplicate(x[rows], 1) @ weights
        raw = raw.reshape(len(raw), 6, 5).transpose(1, 0, 2)+b[:, None, :]
        err = float(np.max(np.abs(raw-scores[:, rows])))
        if not err < 2e-10:
            raise ValueError("AKsame duplicate scores changed")
        score_error = max(score_error, err)
    penalty = np.asarray(equations.GRID)[:, :1]*np.array([1., 1., 10., 1., 10.])

    def cost(a):
        per_output = penalty*np.sum(a[:, 3671:-639]**2, axis=1)
        return np.column_stack((per_output, per_output.sum(1)))

    penalty_error = float(np.max(np.abs(cost(expanded)-cost(w))))
    if not penalty_error < 2e-10:
        raise ValueError("AKsame duplicate penalty changed")
    return dict(duplicate_scores=score_error, duplicate_penalty=penalty_error)


def verify(t, f, z, ac, h, y, blocks, heads):
    """Use the equal-width physical normal equations, pairing each head with its own rows."""
    if (set(blocks) != set(WIDTHS) or set(heads) != set(WIDTHS)
            or tuple(WIDTHS.values()) != tuple(equations.WIDTHS.values())):
        raise ValueError("Incomplete AK replay or invalid observation layout")
    slots = dict(zip(equations.WIDTHS, WIDTHS, strict=True))
    inputs = {k: blocks[v] for k, v in slots.items()}
    paths = {k: heads[v] for k, v in slots.items()}
    return equations.verify(t, f, z, ac, h, y, inputs, paths)
