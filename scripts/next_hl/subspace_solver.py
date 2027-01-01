"""Partition-local AA generalized eigenspaces and hard-constrained ridge paths."""

import numpy as np
from scipy.linalg import cho_solve, eigh

from . import constraint, masked_ridge

NAMES = ("AA", "AAlow", "AAperm", "AAopen", "AAmi0", "AAhalf", "AAall", "AAoff")
GRID = constraint.GRID
WIDTH = 408
MI = 1
REF = GRID.index((10., 10.))


def _symmetric(matrix):
    return (matrix + matrix.T) * .5


def _permute(u):
    """Move each occupancy and its scatter block together by half the dictionary."""
    order = np.roll(np.arange(24), 12)
    scatter = np.arange(24, WIDTH).reshape(24, 16)[order].ravel()
    return u[np.r_[order, scatter]]


def _spaces(a, b):
    """Whiten the retained span of B, then use the original Euclidean penalty."""
    a, b = _symmetric(a), _symmetric(b)
    eigen, vectors = eigh(b, driver="evd")
    keep = eigen > eigen[-1] * 1e-12
    rank = int(keep.sum())
    if rank < 48:
        raise ValueError(f"AA effective rank {rank} below 48")
    white = vectors[:, keep] / np.sqrt(eigen[keep])
    reduced = _symmetric(white.T @ a @ white)
    rho, axes = eigh(reduced, driver="evd")
    gaps = {name: float(rho[i] - rho[i - 1]) for name, i in
            (("top12", -12), ("top24", -24), ("low24", 24))}
    if min(gaps.values()) < 1e-10:
        raise ValueError(f"AA spectral cut not separated: {gaps}")
    # First twelve QR columns span the leading twelve generalized directions.
    top = np.linalg.qr(white @ axes[:, :-25:-1], mode="reduced")[0]
    low = np.linalg.qr(white @ axes[:, :24], mode="reduced")[0]
    bases = {"AA": top, "AAlow": low, "AAperm": _permute(top), "AAhalf": top[:, :12].copy()}
    residual = float(np.max(np.abs(reduced @ axes - axes * rho)))
    orth = max(float(np.max(np.abs(u.T @ u - np.eye(u.shape[1])))) for u in bases.values())
    if (not max(residual, orth) < 1e-7 or rho[0] < -1e-7 or rho[-1] > 1 + 1e-7):
        raise ValueError("AA generalized eigensystem failed validation")
    diagnostics = dict(rank=rank, b_min=float(eigen[0]), b_max=float(eigen[-1]),
                       b_retained_min=float(eigen[keep][0]), rho_min=float(rho[0]), rho_max=float(rho[-1]),
                       gaps=gaps, max_residual=residual, max_orthogonality_error=orth)
    return bases, diagnostics


def _eliminate(gram, rhs, width, penalty):
    """Eliminate the first width columns. The remaining block is still unpenalized."""
    factor = masked_ridge._factor(gram[:width, :width], penalty)
    cross = gram[:width, width:]
    bridge = cho_solve(factor, cross, check_finite=False)
    base = cho_solve(factor, rhs[:width], check_finite=False)
    schur = gram[width:, width:] - cross.T @ bridge
    return _symmetric(schur), rhs[width:] - cross.T @ base, base, bridge


def _restricted(schur, rhs, penalty, u):
    if u is None:
        return cho_solve(masked_ridge._factor(schur, penalty), rhs, check_finite=False)
    factor = masked_ridge._factor(u.T @ schur @ u, penalty)
    return u @ cho_solve(factor, u.T @ rhs, check_finite=False)


def _mode(name, output):
    if name == "AAall":
        return "AA"
    if name == "AAoff" or (name == "AAmi0" and output == MI):
        return "AAoff"
    return name if output == MI else "AAopen"


def _fit(t, f, z, h, y, mask, base):
    # H is scaled once in the training partition. T, F and Z keep their raw units.
    x = np.column_stack((t, f, z, h))
    nbase = t.shape[1] + f.shape[1]
    start = nbase + WIDTH
    mean, prior = x.mean(0), y.mean(0)
    constant = np.ptp(x, axis=0) == 0
    mean[constant] = x[0, constant]
    x -= mean
    active = ~constant[start:]
    scale = np.zeros(h.shape[1])
    scale[active] = .1 / x[:, start:][:, active].std(0)
    x[:, start:] *= scale
    gram, rhs = x.T @ x, x.T @ (y - prior)
    del x
    weights = {name: np.zeros((len(GRID), len(mean), 5)) for name in NAMES}
    systems = masked_ridge._requests({"K": mask}, np.asarray(GRID), None, {"K": base}, active, 5)
    b = gram[nbase:start, nbase:start]
    bases = None

    # Process the reference MI system first. Its unpenalized Z Schur complement
    # equals B - A and does not use the right-hand side or any labels.
    reference = ("K", REF, MI)
    for penalty in sorted(systems, key=lambda p: p != 10.):
        rest, target, old, bridge = _eliminate(gram, rhs, nbase, penalty)
        entries = sorted(systems[penalty].values(), key=lambda item: reference not in item[2])
        for allowed, diagonal, tasks in entries:
            cols = np.r_[WIDTH + allowed, :WIDTH]
            outputs = sorted({j for _, _, j in tasks})
            schur, right, intercept, via_h = _eliminate(
                rest[np.ix_(cols, cols)], target[np.ix_(cols, outputs)], len(allowed), diagonal)
            if reference in tasks:
                bases, diagnostics = _spaces(b - schur, b)
            if bases is None:
                raise ValueError("Missing first AA reference system")
            modes = {(_mode(name, j), j) for name in NAMES for j in outputs}
            solved = {}
            for mode in ("AAopen", "AAoff", *bases):
                selected = [j for j in outputs if (mode, j) in modes]
                if not selected:
                    continue
                ix = [outputs.index(j) for j in selected]
                wz = (np.zeros((WIDTH, len(ix))) if mode == "AAoff"
                      else _restricted(schur, right[:, ix], penalty, bases.get(mode)))
                wh = intercept[:, ix] - via_h @ wz
                path = np.zeros((len(mean), len(ix)))
                path[:nbase] = old[:, selected] - bridge[:, cols] @ np.vstack((wh, wz))
                path[nbase:start] = wz
                path[start + allowed] = scale[allowed, None] * wh
                for j, w in zip(selected, path.T, strict=True):
                    solved[mode, j] = w
            for name in NAMES:
                for _, g, j in tasks:
                    weights[name][g, :, j] = solved[_mode(name, j), j]
    heads = {name: (w, prior - mean @ w) for name, w in weights.items()}
    for w, bias in heads.values():
        if (not np.isfinite(w).all() or not np.isfinite(bias).all()
                or w[:, start:][:, ~mask].any() or w[:, start:][:, ~active].any()):
            raise ValueError("Invalid or forbidden AA coefficient")
    return heads, bases, diagnostics


def solve(t, f, z, h, y):
    """Fit all six grid points and eight arms on training rows only, in raw column order."""
    arrays = [masked_ridge._finite(x, name) for x, name in
              zip((t, f, z, h, y), ("T", "F", "Z", "Irel", "targets"), strict=True)]
    if (any(x.ndim != 2 or not len(x) for x in arrays)
            or any(x.shape != (len(arrays[0]), d) for x, d in
                   zip(arrays, (1895, 408, 408, 639, 5), strict=True))):
        raise ValueError("Expected aligned training T, F, Z, Irel and five targets")
    return _fit(*arrays, *constraint.specification("K"))
