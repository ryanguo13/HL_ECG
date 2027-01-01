"""AI: three-phase transverse steps, with the energy of the same-phase projection."""

import numpy as np


def _ai_center(x):
    offset = x-x[:, :1]
    return (offset-offset.mean(axis=1, keepdims=True))/np.sqrt(x.shape[1])


def _ai_transverse(step, axis):
    power = np.sum(axis*axis, axis=2, keepdims=True)
    along = np.sum(step*axis, axis=2, keepdims=True)
    return (power*step-along*axis)/(power+1./144.)


def _ai_bend(x, step, shift=False):
    axis = x[:, 1:-1]
    if shift:
        axis = np.roll(axis, axis.shape[1]//2, axis=1)
    incoming = _ai_transverse(step[:, :-1], axis)
    outgoing = _ai_transverse(step[:, 1:], axis)
    product = incoming.swapaxes(1, 2) @ outgoing
    return (product+product.swapaxes(1, 2))/(4*x.shape[1])


def _ai_match(v, w, diagnostic=None):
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


def _ai_pool(x):
    v = np.median(x, axis=0).ravel()
    return v/np.sqrt(2.*(np.sum(v*v)+1./144.))


def _ai_block(x, ref, names, diagnostic):
    c = _ai_center(x)
    moment = (ref.swapaxes(1, 2) @ ref)/ref.shape[1]
    w = c @ moment
    out = {}
    if "AIsame" in names:
        out["AIsame"] = _ai_pool(w)
    if "AI" in names or "AIshift" in names or "AIsym" in names:
        step = np.diff(ref, axis=1)
        symmetric = moment-(step.swapaxes(1, 2) @ step)/(2*ref.shape[1])
        for i, name in enumerate(("AI", "AIshift", "AIsym")):
            if name in names:
                matrix = symmetric
                if name != "AIsym":
                    matrix = symmetric+_ai_bend(ref, step, name == "AIshift")
                stat = None if diagnostic is None else diagnostic[i]
                out[name] = _ai_pool(_ai_match(c @ matrix, w, stat))
    return out


def _ai_codes(u, r, names, diagnostic=None):
    widths = {"AI": 336, "AIshift": 336, "AIsym": 336, "AIsame": 336,
              "AIq": 192, "AIr": 144, "AIoff": 0}
    if (u.ndim != 3 or u.shape[1:] != (16, 12) or r.shape != (len(u), 12, 12)
            or not np.isfinite(u).all() or not np.isfinite(r).all()):
        raise ValueError("Invalid AI trajectory geometry")
    if any(k not in widths for k in names):
        raise ValueError("Unknown AI measurement")
    if not len(u):
        return {k: np.zeros(widths[k]) for k in names}
    b = r/np.sqrt(1.+np.sum(r*r, axis=2, keepdims=True))
    q_names = tuple("AI" if k == "AIq" else k for k in names if k != "AIr")
    r_names = tuple("AI" if k == "AIr" else k for k in names if k != "AIq")
    q = _ai_block(u, b, q_names, None if diagnostic is None else diagnostic[:, 0])
    rep = _ai_block(b, u, r_names, None if diagnostic is None else diagnostic[:, 1])
    out = {}
    for k in names:
        if k == "AIoff":
            out[k] = np.empty(0)
        elif k == "AIq":
            out[k] = q["AI"]
        elif k == "AIr":
            out[k] = rep["AI"]
        else:
            out[k] = np.concatenate((q[k], rep[k]))
    return out


def _ai_row(name, x):
    u, r, q = _ai_beats(x)
    extra = _ai_codes(u, r, (name,))[name]
    suffix = _i_summary(r, q)[2] if len(q) else np.zeros(288)
    return np.concatenate((extra, block_H(x)[2], suffix))
