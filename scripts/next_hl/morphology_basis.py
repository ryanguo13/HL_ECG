"""Fold-local, orthonormal restrictions on T's morphology and odd coefficients."""

import numpy as np


NAMES = ("M", "Mshift", "Mlow", "Mdrop", "Mopen", "Mpruned")
WIDTH = 1895
# The 36 global F3 measurements contain five missing flags. Skip those
# and the 12 individual lead flags, then retain all remaining F3 columns.
PARENT = np.concatenate((np.delete(np.arange(294, 330), [0, 5, 8, 11, 16]),
                         np.arange(342, 583)))
ODD = np.arange(1351, 1623)
PARENT.flags.writeable = ODD.flags.writeable = False
_ROOT2 = np.sqrt(2.)


def _matrix(x, width):
    a = np.asarray(x)
    if (a.ndim != 2 or a.shape[1] != width or a.dtype.kind not in "fiu"
            or not np.isfinite(a).all()):
        raise ValueError(f"Expected a finite real matrix with {width} columns")
    return a.astype(np.float64, copy=False)


def _correlation(x, tol):
    # Both advanced-indexed arrays are private copies. Neither the training
    # matrix nor the observations used for prediction are centered in place.
    p, o = x[:, PARENT], x[:, ODD]
    if (not np.allclose(o, np.tanh(p), rtol=0., atol=tol)
            or not np.allclose(x[:, 1623:], o * o, rtol=0., atol=tol)):
        raise ValueError("T parent, odd or even column mapping changed")
    for a in (p, o):
        constant = np.ptp(a, axis=0) == 0
        a -= a.mean(axis=0)
        a[:, constant] = 0.
        # Rescale before squaring so tiny nonconstant columns retain their norm.
        scale = np.max(np.abs(a), axis=0)
        np.divide(a, scale, out=a, where=scale > 0)
    norm = np.sqrt((p * p).sum(axis=0) * (o * o).sum(axis=0))
    rho = np.divide((p * o).sum(axis=0), norm, out=np.zeros_like(norm), where=norm > 0)
    return np.clip(rho, -1., 1.)


class MorphologyBasis:
    """Implicit matrix A with disjoint, unit-norm columns. Only the T block changes."""

    def __init__(self, name, rho):
        self.name = name
        self.rho = rho
        rank = np.argsort(-rho, kind="stable")
        count = {"Mpruned": 272, "Mopen": 0}.get(name, 136)
        self.selected = np.sort(rank[136:] if name == "Mlow" else rank[:count])
        self.selected.flags.writeable = self.rho.flags.writeable = False
        self._keep = np.delete(np.arange(WIDTH), ODD[self.selected])
        self.width = len(self._keep)
        ties = self.selected[:0] if name == "Mdrop" else self.selected
        self._p = PARENT[ties]
        self._o = ODD[np.roll(ties, 68) if name == "Mshift" else ties]

    def transform(self, x):
        """Return x @ A. Parent positions precede every deletion, so never move."""
        x = _matrix(x, WIDTH)
        out = x[:, self._keep]
        out[:, self._p] = (x[:, self._p] + x[:, self._o]) / _ROOT2
        return out

    def expand(self, w):
        """Map a reduced coefficient matrix back to T's original row order, A @ w."""
        w = _matrix(np.asarray(w).T, self.width).T
        out = np.zeros((WIDTH, w.shape[1]))
        out[self._keep] = w
        out[self._p] = out[self._o] = w[self._p] / _ROOT2
        return out

    def reduce(self, w):
        """Apply A.T to full coefficients, a left inverse on the constrained space."""
        return self.transform(np.asarray(w).T).T


def fit_basis(x, name):
    """Rank centered Pearson correlations using this training partition only."""
    if name not in NAMES:
        raise ValueError("Unregistered morphology design")
    a = np.asarray(x)
    x = _matrix(a, WIDTH)
    if not len(x):
        raise ValueError("Empty training partition")
    tol = 8 * np.finfo(a.dtype if a.dtype.kind == "f" else np.float64).eps
    return MorphologyBasis(name, _correlation(x, tol))
