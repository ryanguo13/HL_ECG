"""AF. Synchronous QRS and repolarization inner products and signed areas."""

import numpy as np


def _af_measures(u, b):
    """Beat, QRS time, then repolarization time or lexicographic lead pair."""
    d = np.einsum("nti,npi->ntp", u, b) / np.sqrt(192.)
    m = b.mean(axis=1)
    i, j = np.triu_indices(12, 1)
    w = (u[:, :, i]*m[:, None, j] - u[:, :, j]*m[:, None, i]) / 4.
    return d, w


def _af_pool(block):
    v = np.median(block, axis=0).ravel()
    return v / np.sqrt(2.*(np.sum(v*v) + 1./144.))


def _af_order(x):
    return np.argsort(np.sum(x*x, axis=2), axis=1, kind="stable")


def _af_codes(u, r, names):
    """u is H's normalized trajectory divided by sqrt(12), sampled on I's beats."""
    if (u.ndim != 3 or u.shape[1:] != (16, 12) or r.shape != (len(u), 12, 12)
            or not np.isfinite(u).all() or not np.isfinite(r).all()):
        raise ValueError("Invalid AF trajectory geometry")
    widths = {"AF": 1248, "AFturn": 1248, "AFqrank": 1248, "AFrrank": 1248,
              "AFdot": 192, "AFwedge": 1056, "AFoff": 0}
    if any(k not in widths for k in names):
        raise ValueError("Unknown AF measurement")
    if not len(u):
        return {k: np.zeros(widths[k]) for k in names}
    b = r / np.sqrt(1. + np.sum(r*r, axis=2, keepdims=True))
    d, w = _af_measures(u, b)
    # The b ordering only permutes D's columns. Reuse the exact W, including signed zeroes.
    base_w = _af_pool(w)
    out = {}
    for k in names:
        if k == "AFoff":
            out[k] = np.empty(0)
        elif k == "AFdot":
            out[k] = _af_pool(d)
        elif k == "AFwedge":
            out[k] = base_w
        elif k == "AFturn":
            td, tw = _af_measures(u, np.roll(b, 6, axis=2))
            out[k] = np.concatenate((_af_pool(td), _af_pool(tw)))
        elif k == "AFqrank":
            order = _af_order(u)[:, :, None]
            qd = np.take_along_axis(d, order, axis=1)
            qw = np.take_along_axis(w, order, axis=1)
            out[k] = np.concatenate((_af_pool(qd), _af_pool(qw)))
        elif k == "AFrrank":
            rd = np.take_along_axis(d, _af_order(b)[:, None, :], axis=2)
            out[k] = np.concatenate((_af_pool(rd), base_w))
        else:
            out[k] = np.concatenate((_af_pool(d), base_w))
    return out


def _af_row(name, x):
    """The compiled AC program supplies H and the exact pre-median I measurements."""
    u, r, q = _af_beats(x)
    extra = _af_codes(u, r, (name,))[name]
    suffix = _i_summary(r, q)[2] if len(q) else np.zeros(288)
    return np.concatenate((extra, block_H(x)[2], suffix))
