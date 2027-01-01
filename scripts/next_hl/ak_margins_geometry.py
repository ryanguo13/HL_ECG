"""Recover the two AK operations in the units of the released same-phase code."""

import numpy as np

from .ag_margins import ATOL
from .aj_margins_projection import SIDES


ADJUSTED = ("AK", "AKshift", "AKdiag")
STEPS = ("scatter_parallel", "scatter_orthogonal", "restore_parallel", "restore_orthogonal")


def _dot(x, y):
    return np.einsum("ij,ij->i", x, y)


def _parallel(x, origin):
    mass = _dot(origin, origin)
    factor = np.divide(_dot(x, origin), mass, out=np.zeros_like(mass), where=mass > 0)
    return factor[:, None]*origin


def split(origin, final, stats):
    """Recover a/D from the saved adjusted norm, without fitting or rereading strips."""
    if (origin.ndim != 2 or origin.shape != final.shape or stats.shape != (len(origin), 11)
            or not all(np.isfinite(x).all() for x in (origin, final, stats)) or (stats < 0).any()):
        raise ValueError("Invalid AK diagnostic arrays")
    beats, _, h2, a2, target, actual, delta2 = stats[:, :7].T
    short = beats < 5
    if (np.any(a2 > h2+ATOL) or np.any(a2 < .25*h2-ATOL) or np.any(a2[short] != h2[short])
            or np.any(final[short] != origin[short]) or np.any(origin[h2 == 0])
            or np.any(final[h2 == 0]) or np.any((h2 > 0) != (a2 > 0))):
        raise ValueError("Unexpected AK attenuation or fallback")
    ratio = np.sqrt(np.divide(a2, h2, out=np.ones_like(a2), where=h2 > 0))
    shrunk = ratio[:, None]*final
    scatter, restore = shrunk-origin, final-shrunk
    s, r = _parallel(scatter, origin), _parallel(restore, origin)
    parts = np.stack((s, scatter-s, r, restore-r), axis=1)
    delta, along, across = final-origin, s+r, parts[:, 1]+parts[:, 3]
    d2 = 2*(h2+1/144)
    # Equal endpoint lengths imply <b(h), delta> = -||delta||²/2, even for short strips.
    errors = np.column_stack((_dot(origin, origin)-target, target-h2/d2,
                              _dot(final, final)-actual, target-actual, _dot(shrunk, shrunk)-a2/d2,
                              _dot(delta, delta)-delta2, _dot(delta, origin)+delta2/2,
                              _dot(parts[:, 1], origin), _dot(parts[:, 3], origin),
                              _dot(along, along)+_dot(across, across)-delta2,
                              (parts.sum(1)-delta)))
    error = float(np.max(abs(errors)))
    if not error < ATOL:
        raise ValueError("Inconsistent AK energy or decomposition")
    summary = dict(h2=float(h2.sum()), a2=float(a2.sum()), scaled_h2=float(target.sum()),
                   step_ss=np.einsum("ijk,ijk->j", parts, parts).tolist(),
                   cross=[float(2*_dot(parts[:, j], parts[:, j+2]).sum()) for j in (0, 1)],
                   along_ss=float(_dot(along, along).sum()), across_ss=float(_dot(across, across).sum()),
                   delta_ss=float(_dot(delta, delta).sum()), error=error)
    return parts, summary


def decompose(blocks, stats):
    """Only AK needs per-row parts downstream. Publish aggregate diagnostics for all three."""
    origin = blocks["AKsame"]
    saved = np.empty((len(origin), 4, 336))
    geometry = {}
    for j, name in enumerate(ADJUSTED):
        geometry[name] = {}
        for k, (side, sl) in enumerate(zip(("Q", "R"), SIDES, strict=True)):
            pieces, row = split(origin[:, sl], blocks[name][:, sl], stats[:, j, k])
            geometry[name][side] = row
            if name == "AK":
                saved[:, :, sl] = pieces
            else:
                x, y = blocks["AK"][:, sl]-origin[:, sl], blocks[name][:, sl]-origin[:, sl]
                den = np.sqrt(_dot(x, x)*_dot(y, y))
                use = den > 0
                row["nonzero_both"] = int(use.sum())
                row["cosine_mean"] = float(np.mean(_dot(x, y)[use]/den[use])) if use.any() else None
                row["smaller"] = int(np.sum(_dot(x, x) > _dot(y, y)))
    return saved, geometry
