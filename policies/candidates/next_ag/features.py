"""AG. Center one trajectory and weight its changes with the other trajectory's second moment."""

import numpy as np


def _ag_center(x):
    # Subtract a common origin first so that a stationary beat centers to exactly zero.
    offset = x - x[:, :1, :]
    return (offset - offset.mean(axis=1, keepdims=True)) / np.sqrt(x.shape[1])


def _ag_transfer(centered, reference):
    moment = (reference.swapaxes(1, 2) @ reference) / reference.shape[1]
    return centered @ moment


def _ag_iso(centered, measured):
    c2 = np.sum(centered*centered, axis=(1, 2), keepdims=True)
    m2 = np.sum(measured*measured, axis=(1, 2), keepdims=True)
    ratio = np.divide(m2, c2, out=np.zeros_like(c2), where=c2 > 0.)
    return centered * np.sqrt(ratio)


def _ag_rank(original, measured):
    order = np.argsort(np.sum(original*original, axis=2), axis=1, kind="stable")
    return np.take_along_axis(measured, order[:, :, None], axis=1)


def _ag_pool(x):
    v = np.median(x, axis=0).ravel()
    return v / np.sqrt(2.*(np.sum(v*v) + 1./144.))


def _ag_codes(u, r, names):
    """I's raw phase responses r and H's normalized QRS vectors u on the same beats."""
    if (u.ndim != 3 or u.shape[1:] != (16, 12) or r.shape != (len(u), 12, 12)
            or not np.isfinite(u).all() or not np.isfinite(r).all()):
        raise ValueError("Invalid AG trajectory geometry")
    widths = {"AG": 336, "AGturn": 336, "AGiso": 336, "AGrank": 336,
              "AGq": 192, "AGr": 144, "AGoff": 0}
    if any(k not in widths for k in names):
        raise ValueError("Unknown AG measurement")
    if not len(u):
        return {k: np.zeros(widths[k]) for k in names}
    b = r / np.sqrt(1. + np.sum(r*r, axis=2, keepdims=True))
    cu, cb = _ag_center(u), _ag_center(b)
    q, rep = _ag_transfer(cu, b), _ag_transfer(cb, u)
    out = {}
    for k in names:
        if k == "AGoff":
            out[k] = np.empty(0)
        elif k == "AGq":
            out[k] = _ag_pool(q)
        elif k == "AGr":
            out[k] = _ag_pool(rep)
        else:
            if k == "AGturn":
                x = _ag_transfer(cu, np.roll(b, 6, axis=2))
                y = _ag_transfer(cb, np.roll(u, 6, axis=2))
            elif k == "AGiso":
                x, y = _ag_iso(cu, q), _ag_iso(cb, rep)
            elif k == "AGrank":
                x, y = _ag_rank(u, q), _ag_rank(b, rep)
            else:
                x, y = q, rep
            out[k] = np.concatenate((_ag_pool(x), _ag_pool(y)))
    return out


def _ag_row(name, x):
    """The compiled AC program supplies H and the exact pre-median I measurements."""
    u, r, q = _ag_beats(x)
    extra = _ag_codes(u, r, (name,))[name]
    suffix = _i_summary(r, q)[2] if len(q) else np.zeros(288)
    return np.concatenate((extra, block_H(x)[2], suffix))
