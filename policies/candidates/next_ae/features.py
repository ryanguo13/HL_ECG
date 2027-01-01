"""AE. Off-diagonal lead products of the signed peak and repolarization responses."""

import numpy as np


def _ae_shrink(x):
    return x / np.sqrt(1. + (x*x).sum(axis=-1, keepdims=True))


def _ae_measures(a, b):
    """Return beat by phase by pair arrays, in the upper triangle's row-major order."""
    i, j = np.triu_indices(12, 1)
    ab, ba = a[:, None, i]*b[:, :, j], a[:, None, j]*b[:, :, i]
    return (ab + ba) / np.sqrt(24.), (ab - ba) / np.sqrt(24.)


def _ae_codes(q, r, names):
    if (q.ndim != 2 or q.shape[1:] != (12,) or r.shape != (len(q), 12, 12)
            or not np.isfinite(q).all() or not np.isfinite(r).all()):
        raise ValueError("Invalid AE beat geometry")
    a, b = _ae_shrink(q), _ae_shrink(r)
    result = {}
    for name in names:
        if name not in ("AE", "AEamp", "AEsort", "AEpool", "AEsym", "AEskew", "AEoff"):
            raise ValueError("Unknown AE measurement")
        if name == "AEoff":
            result[name] = np.empty(0)
            continue
        if not len(q):
            result[name] = np.zeros(792 if name in ("AEsym", "AEskew") else 1584)
            continue
        left, right = a, b
        if name == "AEamp":
            left = np.abs(a)
        if name == "AEsort":
            right = np.sort(b, axis=1)
        if name == "AEpool":
            left, right = (np.median(x, axis=0, keepdims=True) for x in (a, b))
        s, d = _ae_measures(left, right)
        blocks = (s,) if name == "AEsym" else (d,) if name == "AEskew" else (s, d)
        result[name] = np.concatenate([np.median(x, axis=0).ravel() for x in blocks])
    return result


def _ae_row(name, x):
    """The generated AC program provides the original Hloop and I measurement functions."""
    r, q = _ae_beats(x)
    added = _ae_codes(q, r, (name,))[name]
    old = _i_summary(r, q)[2] if len(q) else np.zeros(288)
    return np.concatenate((added, block_H(x)[2], old))
