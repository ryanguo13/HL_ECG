"""AP. Phase and chest-lead allocation of median predicted difference energy."""

import numpy as np


def _ap_rms_row(x):
    return np.vstack((x, np.sqrt(np.mean(x*x, axis=0))))


def _ap_channels(p, scale):
    """Return matched [U, D] rows and the magnitude model with P's energy margins."""
    length = np.linalg.norm(p)
    if length <= 1.e-10:
        return np.zeros((3, len(p)+1, 12)), np.zeros_like(p), length
    a = np.linalg.norm(p, axis=1)
    b = np.linalg.norm(p, axis=0)
    expected = np.outer(a, b)/length
    u = np.tanh(_ap_rms_row(p)/scale)
    d = _ap_rms_row((np.abs(p)-expected)/np.sqrt(p*p+expected*expected+.005**2))
    amplitude = _ap_rms_row(np.abs(p)/np.sqrt(p*p+.005**2))
    # With L above the floor the amplitude norm is strictly positive.
    amplitude *= np.linalg.norm(d)/np.linalg.norm(amplitude)
    ordered = d.copy()
    ordered[:-1] = np.sort(d[:-1], axis=0)
    rows = np.empty((3, len(p)+1, 12))
    rows[:, :, :6] = u
    rows[:, :, 6:] = d, amplitude, ordered
    return rows, expected, length


def _ap_block(voltage, scale, diagnostic=None):
    p = np.median(_ao_predict(voltage)[1], axis=0)
    rows, expected, length = _ap_channels(p, scale)
    h = rows.reshape(3, -1)
    norms = np.linalg.norm(h, axis=1)
    # Matched lengths permit one denominator, keeping U bitwise identical.
    codes = h/np.sqrt(2.*(norms[0]**2+1.))
    if diagnostic is not None:
        normalized = codes.reshape(rows.shape)
        diagnostic[:, :2] = len(voltage), length <= 1.e-10
        diagnostic[:, 2] = norms
        diagnostic[:, 3] = codes[0] @ codes[0]
        diagnostic[:, 4] = np.sum(codes**2, axis=1)
        diagnostic[:, 5] = np.sum((codes-codes[0])**2, axis=1)
        diagnostic[:, 6] = np.sum(normalized[:, :, :6]**2, axis=(1, 2))
        diagnostic[:, 7] = np.sum(normalized[:, :, 6:]**2, axis=(1, 2))
        diagnostic[:, 8] = length
        diagnostic[:, 9] = np.linalg.norm(rows[0, :, 6:])
        for i, axis in enumerate((1, 0)):
            diagnostic[:, 10+i] = np.max(abs(np.sum(p*p, axis=axis)-np.sum(expected**2, axis=axis)))
    return codes


def _ap_products(qrs, rep, diagnostic=None):
    k = len(qrs)
    if (qrs.shape != (k, 16, 12) or rep.shape != (k, 12, 12)
            or not np.isfinite(qrs).all() or not np.isfinite(rep).all()):
        raise ValueError("Invalid AP voltage geometry")
    if k < 5:
        if diagnostic is not None:
            diagnostic.fill(0.)
            diagnostic[..., 0] = k
            diagnostic[..., 1] = k > 0
        return np.zeros((3, 336))
    q = _ap_block(qrs, .05, None if diagnostic is None else diagnostic[:, 0])
    r = _ap_block(rep, .02, None if diagnostic is None else diagnostic[:, 1])
    return np.column_stack((q, r))


def _ap_codes(qrs, rep, names, diagnostic=None):
    keys = ("AP", "APabs", "APsort", "APbase", "APq", "APr", "APoff")
    if any(name not in keys for name in names):
        raise ValueError("Unknown AP measurement")
    base = _al_codes(qrs, rep, ("AL",))["AL"]
    if len(qrs) >= 5:
        qrs = _al_interpolate(qrs, _al_offsets(qrs))
        rep = _al_interpolate(rep, _al_offsets(rep))
    extra = _ap_products(qrs, rep, diagnostic)
    out = {"APbase": base, "APoff": np.empty(0)}
    for i, name in enumerate(keys[:3]):
        if name in names:
            out[name] = np.concatenate((base, extra[i]))
    if "APq" in names:
        out["APq"] = np.concatenate((base, extra[0, :192]))
    if "APr" in names:
        out["APr"] = np.concatenate((base, extra[0, 192:]))
    return {name: out[name] for name in names}


def _ap_row(name, x):
    qrs, rep, q = _al_beats(x)
    extra = _ap_codes(qrs, rep, (name,))[name]
    suffix = _i_summary(np.tanh(rep/.1), q)[2] if len(q) else np.zeros(288)
    return np.concatenate((extra, block_H(x)[2], suffix))
