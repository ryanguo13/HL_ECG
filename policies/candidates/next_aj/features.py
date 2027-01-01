"""AJ: retain same-phase changes and add the persistent component along each reference axis."""

import numpy as np


def _aj_center(x):
    offset = x-x[:, :1]
    return (offset-offset.mean(axis=1, keepdims=True))/np.sqrt(x.shape[1])


def _aj_persistent(y, x):
    """Each reference phase weighs its own temporal mean against fluctuations on that axis."""
    mean = y.mean(axis=1, keepdims=True)
    axes = x.swapaxes(1, 2)
    s = (mean @ axes)[:, 0]
    projection = (y-mean) @ axes
    v = np.sum(projection*projection, axis=1)/y.shape[1]
    weight = s*np.abs(s)/np.sqrt(s*s+v+1./144.)
    return (weight[:, None] @ x)[:, 0]/x.shape[1], (s[:, None] @ x)[:, 0]/x.shape[1]


def _aj_match(v, w, diagnostic=None):
    ev = np.sum(v*v, axis=1)
    ew = np.sum(w*w, axis=1)
    nv, nw = np.sqrt(ev), np.sqrt(ew)
    floor = np.maximum(nw/12, 1e-12)
    gain = nw/np.maximum(nv, floor)
    result = v*gain[:, None]
    if diagnostic is not None:
        hit = nv < floor
        actual = np.sum(result*result, axis=1)
        err = abs(actual-ew)
        diagnostic[:11] = (len(w), np.sum(hit & (nw/12 >= 1e-12)), np.sum(hit & (nw/12 < 1e-12)),
                         np.sum(ew), np.sum(ew[hit]), np.sum(actual), np.sum(err),
                         np.max(err), np.max(np.where(hit, 0., err)), np.max(gain),
                         np.max(abs(actual-ev*gain**2)))
    return result


def _aj_pool(x):
    v = np.median(x, axis=0).ravel()
    return v/np.sqrt(2.*(np.sum(v*v)+1./144.))


def _aj_block(x, ref, names, diagnostic):
    c = _aj_center(x)
    moment = (ref.swapaxes(1, 2) @ ref)/ref.shape[1]
    w = _aj_pool(c @ moment)
    out = {}
    if "AJsame" in names:
        out["AJsame"] = w
    if "AJ" in names or "AJturn" in names or "AJflat" in names:
        p, flat = _aj_persistent(x, ref)
        level = _aj_pool(p)
        n = x.shape[1]
        if "AJ" in names:
            out["AJ"] = (w.reshape(n, 12)+level/np.sqrt(n)).ravel()
        for i, name in enumerate(("AJturn", "AJflat")):
            if name in names:
                a = _aj_persistent(x, np.roll(ref, 6, axis=2))[0] if i == 0 else flat
                stat = None if diagnostic is None else diagnostic[i]
                matched = _aj_match(a, p, stat)
                value = _aj_pool(matched)
                out[name] = (w.reshape(n, 12)+value/np.sqrt(n)).ravel()
                if stat is not None:
                    left, right = np.median(p, axis=0), np.median(matched, axis=0)
                    stat[11:] = (np.sum(left**2), np.sum(right**2), np.sum((left-right)**2),
                                 np.sum(level**2), np.sum(value**2), np.sum((level-value)**2))
    return out


def _aj_codes(u, r, names, diagnostic=None):
    widths = {"AJ": 336, "AJturn": 336, "AJflat": 336, "AJsame": 336,
              "AJq": 192, "AJr": 144, "AJoff": 0}
    if (u.ndim != 3 or u.shape[1:] != (16, 12) or r.shape != (len(u), 12, 12)
            or not np.isfinite(u).all() or not np.isfinite(r).all()):
        raise ValueError("Invalid AJ trajectory geometry")
    if any(k not in widths for k in names):
        raise ValueError("Unknown AJ measurement")
    if not len(u):
        return {k: np.zeros(widths[k]) for k in names}
    b = r/np.sqrt(1.+np.sum(r*r, axis=2, keepdims=True))
    q_names = tuple("AJ" if k == "AJq" else k for k in names if k != "AJr")
    r_names = tuple("AJ" if k == "AJr" else k for k in names if k != "AJq")
    q = _aj_block(u, b, q_names, None if diagnostic is None else diagnostic[:, 0])
    rep = _aj_block(b, u, r_names, None if diagnostic is None else diagnostic[:, 1])
    out = {}
    for k in names:
        if k == "AJoff":
            out[k] = np.empty(0)
        elif k == "AJq":
            out[k] = q["AJ"]
        elif k == "AJr":
            out[k] = rep["AJ"]
        else:
            out[k] = np.concatenate((q[k], rep[k]))
    return out


def _aj_row(name, x):
    u, r, q = _aj_beats(x)
    extra = _aj_codes(u, r, (name,))[name]
    suffix = _i_summary(r, q)[2] if len(q) else np.zeros(288)
    return np.concatenate((extra, block_H(x)[2], suffix))
