"""AQ. Net and returning portions of each predicted chest-lead step."""

import numpy as np


def _aq_travel(p):
    """Allocate signed net displacement across all traversals of each level."""
    x = np.vstack((np.zeros((1, p.shape[1])), np.cumsum(p, axis=0)))
    levels = np.sort(x, axis=0)
    width = np.diff(levels, axis=0)
    low, high = np.minimum(x[:-1], x[1:]), np.maximum(x[:-1], x[1:])
    cover = ((low[:, None] <= levels[None, :-1]) &
             (high[:, None] >= levels[None, 1:]) & (width[None] > 0.))
    up = cover & (p[:, None] > 0.)
    down = cover & (p[:, None] < 0.)
    u, d = up.sum(axis=0), down.sum(axis=0)
    if np.any(np.abs(u-d) > 1):
        raise ValueError("Inconsistent AQ crossing counts")
    share = width / np.maximum(1, np.maximum(u, d))
    chosen = (up & (u > d)) | (down & (u < d))
    a = np.sum(chosen * share, axis=1)
    end = np.sum(p, axis=0)
    errors = (np.max(np.abs(a.sum(axis=0)-np.abs(end))),
              np.max(np.abs((np.sign(p)*a).sum(axis=0)-end)))
    if np.any(a > np.abs(p)+2.e-10) or max(errors) >= 2.e-10:
        raise ValueError("Inconsistent AQ net travel")
    return a, errors


def _aq_channels(p, scale):
    length = np.linalg.norm(p)
    if length <= 1.e-10:
        return np.zeros((3, len(p)+1, 12)), 0., length, (0., 0.)
    a, errors = _aq_travel(p)
    step = np.abs(p)
    total = np.sum(step, axis=0)
    f = np.divide(a, step, out=np.zeros_like(p), where=step > 0.)
    g = np.divide(np.abs(p.sum(axis=0)), total, out=np.zeros_like(total), where=total > 0.)
    angle = np.empty((3, len(p)+1, 6))
    angle[:, -1] = g
    angle[0, :-1] = f
    angle[1, :-1] = g
    angle[2, :-1] = np.roll(f, len(p)//2, axis=0)
    angle = np.clip(angle, 0., 1.)*(np.pi/2.)
    u = np.tanh(np.vstack((p, np.sqrt(np.mean(p*p, axis=0))))/scale)
    rows = np.concatenate((u*np.cos(angle), u*np.sin(angle)), axis=2)
    if np.max(np.abs(rows[:, :, :6]**2 + rows[:, :, 6:]**2 - u*u)) >= 2.e-10:
        raise ValueError("AQ energy drift")
    return rows, np.linalg.norm(u), length, errors


def _aq_block(voltage, scale, diagnostic=None):
    p = np.median(_ao_predict(voltage)[1], axis=0)
    rows, norm, length, errors = _aq_channels(p, scale)
    codes = rows.reshape(3, -1)/np.sqrt(2.*(norm**2+1.))
    if diagnostic is not None:
        normalized = codes.reshape(rows.shape)
        diagnostic[:, :2] = len(voltage), length <= 1.e-10
        diagnostic[:, 2] = norm
        diagnostic[:, 3] = norm**2/(2.*(norm**2+1.))
        diagnostic[:, 4] = np.sum(codes**2, axis=1)
        diagnostic[:, 5] = np.sum((codes-codes[0])**2, axis=1)
        diagnostic[:, 6] = np.sum(normalized[:, :, :6]**2, axis=(1, 2))
        diagnostic[:, 7] = np.sum(normalized[:, :, 6:]**2, axis=(1, 2))
        diagnostic[:, 8] = length
        diagnostic[:, 9] = np.sqrt(np.sum(rows[:, :, 6:]**2, axis=(1, 2)))
        diagnostic[:, 10:] = errors
    return codes


def _aq_products(qrs, rep, diagnostic=None):
    k = len(qrs)
    if (qrs.shape != (k, 16, 12) or rep.shape != (k, 12, 12)
            or not np.isfinite(qrs).all() or not np.isfinite(rep).all()):
        raise ValueError("Invalid AQ voltage geometry")
    if k < 5:
        if diagnostic is not None:
            diagnostic.fill(0.)
            diagnostic[..., 0] = k
            diagnostic[..., 1] = k > 0
        return np.zeros((3, 336))
    q = _aq_block(qrs, .05, None if diagnostic is None else diagnostic[:, 0])
    r = _aq_block(rep, .02, None if diagnostic is None else diagnostic[:, 1])
    return np.column_stack((q, r))


def _aq_codes(qrs, rep, names, diagnostic=None):
    keys = ("AQ", "AQflat", "AQshift", "AQbase", "AQq", "AQr", "AQoff")
    if any(name not in keys for name in names):
        raise ValueError("Unknown AQ measurement")
    base = _al_codes(qrs, rep, ("AL",))["AL"]
    if len(qrs) >= 5:
        qrs = _al_interpolate(qrs, _al_offsets(qrs))
        rep = _al_interpolate(rep, _al_offsets(rep))
    extra = _aq_products(qrs, rep, diagnostic)
    out = {"AQbase": base, "AQoff": np.empty(0)}
    for i, name in enumerate(keys[:3]):
        if name in names:
            out[name] = np.concatenate((base, extra[i]))
    if "AQq" in names:
        out["AQq"] = np.concatenate((base, extra[0, :192]))
    if "AQr" in names:
        out["AQr"] = np.concatenate((base, extra[0, 192:]))
    return {name: out[name] for name in names}


def _aq_row(name, x):
    qrs, rep, q = _al_beats(x)
    extra = _aq_codes(qrs, rep, (name,))[name]
    suffix = _i_summary(np.tanh(rep/.1), q)[2] if len(q) else np.zeros(288)
    return np.concatenate((extra, block_H(x)[2], suffix))
