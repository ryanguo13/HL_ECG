"""AH: ordered cross-phase transport with the energy of the same-phase projection."""

import numpy as np


def _ah_center(x):
    offset = x-x[:, :1]
    return (offset-offset.mean(axis=1, keepdims=True))/np.sqrt(x.shape[1])


def _ah_moment(x, jump=False):
    n = x.shape[1]
    mu = x.mean(axis=1, keepdims=True)
    z = x-mu
    if jump:
        order = np.arange(n)
        order[1:-1] = 1+(3*np.arange(n-2)+1) % (n-2)
        z = z[:, order]
    edge = z[:, :-1].swapaxes(1, 2) @ z[:, 1:]
    ends = z[:, (0, -1)]
    return mu.swapaxes(1, 2) @ mu + (edge+.5*(ends.swapaxes(1, 2) @ ends))/n


def _ah_match(v, w, diagnostic=None):
    ev = np.sum(v*v, axis=(1, 2))
    ew = np.sum(w*w, axis=(1, 2))
    nv, nw = np.sqrt(ev), np.sqrt(ew)
    floor = np.maximum(nw/12, 1e-12)
    gain = nw/np.maximum(nv, floor)
    result = v*gain[:, None, None]
    if diagnostic is not None:
        hit = nv < floor
        actual = np.sum(result*result, axis=(1, 2))
        err = abs(actual-ew)
        diagnostic[:] = (len(w), np.sum(hit & (nw/12 >= 1e-12)), np.sum(hit & (nw/12 < 1e-12)),
                         np.sum(ew), np.sum(ew[hit]), np.sum(actual), np.sum(err),
                         np.max(err), np.max(np.where(hit, 0., err)), np.max(gain),
                         np.max(abs(actual-ev*gain**2)))
    return result


def _ah_pool(x):
    v = np.median(x, axis=0).ravel()
    return v/np.sqrt(2.*(np.sum(v*v)+1./144.))


def _ah_block(x, ref, names, diagnostic):
    c = _ah_center(x)
    w = c @ ((ref.swapaxes(1, 2) @ ref)/ref.shape[1])
    out = {}
    if "AHsame" in names:
        out["AHsame"] = _ah_pool(w)
    if "AH" in names or "AHrev" in names:
        lag = _ah_moment(ref)
    for i, name in enumerate(("AH", "AHrev", "AHjump")):
        if name in names:
            if name == "AHjump":
                matrix = _ah_moment(ref, True)
            else:
                matrix = lag if name == "AH" else lag.swapaxes(1, 2)
            stat = None if diagnostic is None else diagnostic[i]
            out[name] = _ah_pool(_ah_match(c @ matrix, w, stat))
    return out


def _ah_codes(u, r, names, diagnostic=None):
    widths = {"AH": 336, "AHrev": 336, "AHjump": 336, "AHsame": 336,
              "AHq": 192, "AHr": 144, "AHoff": 0}
    if (u.ndim != 3 or u.shape[1:] != (16, 12) or r.shape != (len(u), 12, 12)
            or not np.isfinite(u).all() or not np.isfinite(r).all()):
        raise ValueError("Invalid AH trajectory geometry")
    if any(k not in widths for k in names):
        raise ValueError("Unknown AH measurement")
    if not len(u):
        return {k: np.zeros(widths[k]) for k in names}
    b = r/np.sqrt(1.+np.sum(r*r, axis=2, keepdims=True))
    q_names = tuple("AH" if k == "AHq" else k for k in names if k != "AHr")
    r_names = tuple("AH" if k == "AHr" else k for k in names if k != "AHq")
    q = _ah_block(u, b, q_names, None if diagnostic is None else diagnostic[:, 0])
    rep = _ah_block(b, u, r_names, None if diagnostic is None else diagnostic[:, 1])
    out = {}
    for k in names:
        if k == "AHoff":
            out[k] = np.empty(0)
        elif k == "AHq":
            out[k] = q["AH"]
        elif k == "AHr":
            out[k] = rep["AH"]
        else:
            out[k] = np.concatenate((q[k], rep[k]))
    return out


def _ah_row(name, x):
    u, r, q = _ah_beats(x)
    extra = _ah_codes(u, r, (name,))[name]
    suffix = _i_summary(r, q)[2] if len(q) else np.zeros(288)
    return np.concatenate((extra, block_H(x)[2], suffix))
