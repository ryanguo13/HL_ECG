"""AO. Predict same-segment chest-lead differences from the other leads."""

import numpy as np


def _ao_predict(voltage):
    """Fit six ridge equations per held beat. Never subtract a large outlier Gram."""
    d = np.diff(voltage, axis=1)[:, :, [0, 1, 6, 7, 8, 9, 10, 11]]
    k, m, _ = d.shape
    gram = d.swapaxes(1, 2) @ d
    other = np.zeros_like(gram)
    other[1:] = np.cumsum(gram[:-1], axis=0)
    other[:-1] += np.cumsum(gram[:0:-1], axis=0)[::-1]
    targets = np.arange(2, 8)
    keep = np.stack([np.delete(np.arange(8), j) for j in targets])
    c = other[:, keep[:, :, None], keep[:, None, :]]
    rho = np.trace(c, axis1=2, axis2=3)/700. + (k-1)*m*.005**2
    rhs = other[:, keep, targets[:, None]]
    beta = np.linalg.solve(c + rho[:, :, None, None]*np.eye(7), rhs[..., None])[..., 0]
    x = d[:, :, keep]
    p = np.sum(x*beta[:, None], axis=3)
    shift = np.sum(np.roll(x, -1, axis=0)*beta[:, None], axis=3)
    y = d[:, :, 2:]
    return beta, p, y-p, shift, y-shift


def _ao_block(voltage, p_scale, e_scale, diagnostic=None):
    _, p, e, shift, shifted_e = _ao_predict(voltage)
    signals = np.stack((p, e, shift, shifted_e))
    med = np.median(signals, axis=1)
    rms = np.sqrt(np.mean(med**2, axis=1, keepdims=True))
    med = np.concatenate((med, rms), axis=1)
    ordered = med[1].copy()
    ordered[:-1] = np.sort(ordered[:-1], axis=0)
    predictions = np.tanh(med[[0, 2, 0]]/p_scale)
    residuals = np.tanh(np.stack((med[1], med[3], ordered))/e_scale)
    h = np.concatenate((predictions, residuals), axis=2).reshape(3, -1)
    norms = np.linalg.norm(h, axis=1)
    fallback = min(norms[0], norms[1]) <= 1.e-10
    if fallback:
        codes = np.zeros_like(h)
    else:
        codes = h/np.sqrt(2.*(norms[0]**2+1.))
        codes[1] = h[1]/norms[1]*np.linalg.norm(codes[0])
    if diagnostic is not None:
        rows = codes.reshape(3, -1, 12)
        power = np.sum(signals**2, axis=(1, 2, 3))
        diagnostic[:, :2] = len(voltage), fallback
        diagnostic[:, 2] = norms
        diagnostic[:, 3] = codes[0] @ codes[0]
        diagnostic[:, 4] = np.sum(codes**2, axis=1)
        diagnostic[:, 5] = np.sum((codes-codes[0])**2, axis=1)
        diagnostic[:, 6] = np.sum(rows[:, :, :6]**2, axis=(1, 2))
        diagnostic[:, 7] = np.sum(rows[:, :, 6:]**2, axis=(1, 2))
        diagnostic[:, 8:] = power.reshape(2, 2)[[0, 1, 0]]
    return codes


def _ao_products(qrs, rep, diagnostic=None):
    k = len(qrs)
    if (qrs.shape != (k, 16, 12) or rep.shape != (k, 12, 12)
            or not np.isfinite(qrs).all() or not np.isfinite(rep).all()):
        raise ValueError("Invalid AO voltage geometry")
    if k < 5:
        if diagnostic is not None:
            diagnostic.fill(0.)
            diagnostic[..., 0] = k
            diagnostic[..., 1] = k > 0
        return np.zeros((3, 336))
    q = _ao_block(qrs, .05, .01, None if diagnostic is None else diagnostic[:, 0])
    r = _ao_block(rep, .02, .005, None if diagnostic is None else diagnostic[:, 1])
    return np.column_stack((q, r))


def _ao_codes(qrs, rep, names, diagnostic=None):
    keys = ("AO", "AOshift", "AOsort", "AObase", "AOq", "AOr", "AOoff")
    if any(name not in keys for name in names):
        raise ValueError("Unknown AO measurement")
    base = _al_codes(qrs, rep, ("AL",))["AL"]
    if len(qrs) >= 5:
        qrs = _al_interpolate(qrs, _al_offsets(qrs))
        rep = _al_interpolate(rep, _al_offsets(rep))
    extra = _ao_products(qrs, rep, diagnostic)
    out = {"AObase": base, "AOoff": np.empty(0)}
    for i, name in enumerate(keys[:3]):
        if name in names:
            out[name] = np.concatenate((base, extra[i]))
    if "AOq" in names:
        out["AOq"] = np.concatenate((base, extra[0, :192]))
    if "AOr" in names:
        out["AOr"] = np.concatenate((base, extra[0, 192:]))
    return {name: out[name] for name in names}


def _ao_row(name, x):
    qrs, rep, q = _al_beats(x)
    extra = _ao_codes(qrs, rep, (name,))[name]
    suffix = _i_summary(np.tanh(rep/.1), q)[2] if len(q) else np.zeros(288)
    return np.concatenate((extra, block_H(x)[2], suffix))
