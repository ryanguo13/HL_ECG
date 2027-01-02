"""AM. Modulate signed trajectories by timing in the opposite segment."""

import numpy as np


def _am_position(window):
    """Shrink each lead's timing towards the common energy centroid, beat by beat."""
    w = np.diff(window, axis=1)**2
    t = (np.arange(w.shape[1])+.5)/w.shape[1]
    energy = w.sum(axis=1)
    moment = (w*t[None, :, None]).sum(axis=1)
    total = energy.sum(axis=1, keepdims=True)
    low = total <= 1.e-12
    center = np.divide(moment.sum(axis=1, keepdims=True), total,
                       out=np.zeros_like(total), where=~low)
    d = (moment-center*energy)/(energy+total/144.+1.e-12)
    d[low[:, 0]] = 0.
    return np.median(d, axis=0), low.sum()


def _am_block(voltage, timing, diagnostic=None):
    """The three arms share a fallback and the length of the signed product."""
    k = len(voltage)
    h = np.median(voltage, axis=0)
    d, low = timing
    directions = np.stack((d, np.roll(d, 6), np.abs(d)))
    raw = (h*directions[:, None, :]).reshape(3, -1)
    norms = np.linalg.norm(raw, axis=1)
    fallback = np.min(norms) <= 1.e-10
    if fallback:
        codes = np.zeros_like(raw)
    else:
        main = raw[0]/np.sqrt(2.*(norms[0]**2+1./144.))
        codes = np.vstack((main, raw[1:]/norms[1:, None]*np.linalg.norm(main)))
    if diagnostic is not None:
        diagnostic[:, :7] = np.column_stack((np.full(3, k), np.full(3, fallback), np.full(3, low),
                                             norms, np.full(3, codes[0]@codes[0]),
                                             np.sum(codes*codes, axis=1),
                                             np.sum((codes-codes[0])**2, axis=1)))
        diagnostic[:, 7:] = directions
    return codes


def _am_products(qrs, rep, diagnostic=None):
    """Use full AL-aligned voltages for morphology, with no cross-window differences."""
    k = len(qrs)
    if (qrs.shape != (k, 16, 12) or rep.shape != (k, 12, 12)
            or not np.isfinite(qrs).all() or not np.isfinite(rep).all()):
        raise ValueError("Invalid AM voltage geometry")
    if k < 5:
        if diagnostic is not None:
            diagnostic.fill(0.)
            diagnostic[..., 0] = k
            diagnostic[..., 1] = k > 0
        return np.zeros((3, 336))
    u = qrs/np.sqrt(np.sum(qrs*qrs, axis=2, keepdims=True)+12.*.05**2)
    z = np.tanh(rep/.1)
    v = z/np.sqrt(1.+np.sum(z*z, axis=2, keepdims=True))
    q = _am_block(u, _am_position(rep[:, :6]), None if diagnostic is None else diagnostic[:, 0])
    r = _am_block(v, _am_position(qrs[:, -8:]), None if diagnostic is None else diagnostic[:, 1])
    return np.column_stack((q, r))


def _am_codes(qrs, rep, names, diagnostic=None):
    keys = ("AM", "AMturn", "AMabs", "AMbase", "AMq", "AMr", "AMoff")
    if any(name not in keys for name in names):
        raise ValueError("Unknown AM measurement")
    base = _al_codes(qrs, rep, ("AL",))["AL"]
    if len(qrs) >= 5:
        qrs = _al_interpolate(qrs, _al_offsets(qrs))
        rep = _al_interpolate(rep, _al_offsets(rep))
    extra = _am_products(qrs, rep, diagnostic)
    out = {"AMbase": base, "AMoff": np.empty(0)}
    for i, name in enumerate(keys[:3]):
        if name in names:
            out[name] = np.concatenate((base, extra[i]))
    if "AMq" in names:
        out["AMq"] = np.concatenate((base, extra[0, :192]))
    if "AMr" in names:
        out["AMr"] = np.concatenate((base, extra[0, 192:]))
    return {name: out[name] for name in names}


def _am_row(name, x):
    qrs, rep, q = _al_beats(x)
    extra = _am_codes(qrs, rep, (name,))[name]
    suffix = _i_summary(np.tanh(rep/.1), q)[2] if len(q) else np.zeros(288)
    return np.concatenate((extra, block_H(x)[2], suffix))
