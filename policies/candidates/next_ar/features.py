"""AR. Reconstruct each chest lead's local residual from the other half's leads."""

import numpy as np


def _ar_unit(x):
    lengths = np.linalg.norm(x, axis=0)
    return np.divide(x, lengths, out=np.zeros_like(x), where=lengths > 1.e-12)


def _ar_residual(p, e):
    """Remove gain and first-order timing components separately per chest lead."""
    a = _ar_unit(p)
    slope = np.gradient(p, axis=0)
    b = _ar_unit(slope-a*np.sum(a*slope, axis=0))
    v = e-a*np.sum(a*e, axis=0)-b*np.sum(b*e, axis=0)
    return a, b, v


def _ar_medians(voltage):
    # Always start from the original phase samples of the requested subset.
    aligned = _al_interpolate(voltage, _al_offsets(voltage))
    _, p, e, _, _ = _ao_predict(aligned)
    return np.median(p, axis=0), np.median(e, axis=0)


def _ar_reconstruct(v):
    """Solve all three arms, two directions and six omitted leads in parallel."""
    n = v.shape[1]
    source = np.stack((v[::-1], v, np.roll(v[::-1], n//2, axis=1)))
    keep = np.stack([np.delete(np.arange(6), j) for j in range(6)])
    x = np.take(source, keep, axis=-1).swapaxes(2, 3)
    xt = x.swapaxes(-1, -2)
    gram = xt @ x
    rho = np.trace(gram, axis1=-2, axis2=-1)/5. + n*.001**2
    target = v.swapaxes(1, 2)[..., None]
    beta = np.linalg.solve(gram + rho[..., None, None]*np.eye(5), xt @ target)
    fitted = (x @ beta)[..., 0].swapaxes(-1, -2)
    return beta[..., 0], fitted, fitted.mean(axis=1)


def _ar_compress(x, scale):
    rms = np.sqrt(np.mean(x*x, axis=-2, keepdims=True))
    return np.tanh(np.concatenate((x, rms), axis=-2)/scale)


def _ar_block(voltage, s, t, diagnostic=None):
    p = _ar_medians(voltage)[0]
    v = np.stack([_ar_residual(*_ar_medians(voltage[i::2]))[2] for i in range(2)])
    w = _ar_reconstruct(v)[2]
    u, d = _ar_compress(p, s), _ar_compress(w, t)
    rows = np.concatenate((np.broadcast_to(u, d.shape), d), axis=2)
    h = rows.reshape(3, -1)
    energy = np.sum(h*h, axis=1)
    codes = h/np.sqrt(2.*(energy[:, None]+1.))
    if diagnostic is not None:
        scaled = codes.reshape(rows.shape)
        diagnostic[:, 0] = len(voltage)
        diagnostic[:, 1] = energy == 0.
        diagnostic[:, 2] = np.sqrt(energy)
        diagnostic[:, 3] = energy/(2.*(energy+1.))
        diagnostic[:, 4] = np.sum(codes**2, axis=1)
        diagnostic[:, 5] = np.sum((codes-codes[0])**2, axis=1)
        diagnostic[:, 6] = np.sum(scaled[:, :, :6]**2, axis=(1, 2))
        diagnostic[:, 7] = np.sum(scaled[:, :, 6:]**2, axis=(1, 2))
        diagnostic[:, 8] = np.linalg.norm(u)
        diagnostic[:, 9] = np.sqrt(np.sum(d*d, axis=(1, 2)))
        diagnostic[:, 10] = np.sum(p*p)
        diagnostic[:, 11] = np.sum(w*w, axis=(1, 2))
    return codes


def _ar_products(qrs, rep, diagnostic=None):
    k = len(qrs)
    if (qrs.shape != (k, 16, 12) or rep.shape != (k, 12, 12)
            or not np.isfinite(qrs).all() or not np.isfinite(rep).all()):
        raise ValueError("Invalid AR voltage geometry")
    if k < 5:
        if diagnostic is not None:
            diagnostic.fill(0.)
            diagnostic[..., 0] = k
            diagnostic[..., 1] = k > 0
        return np.zeros((3, 336))
    q = _ar_block(qrs, .05, .01, None if diagnostic is None else diagnostic[:, 0])
    r = _ar_block(rep, .02, .005, None if diagnostic is None else diagnostic[:, 1])
    return np.column_stack((q, r))


def _ar_codes(qrs, rep, names, diagnostic=None):
    keys = ("AR", "ARwithin", "ARshift", "ARbase", "ARq", "ARr", "ARoff")
    if any(name not in keys for name in names):
        raise ValueError("Unknown AR measurement")
    base = _al_codes(qrs, rep, ("AL",))["AL"]
    extra = _ar_products(qrs, rep, diagnostic)
    out = {"ARbase": base, "ARoff": np.empty(0)}
    for i, name in enumerate(keys[:3]):
        if name in names:
            out[name] = np.concatenate((base, extra[i]))
    if "ARq" in names:
        out["ARq"] = np.concatenate((base, extra[0, :192]))
    if "ARr" in names:
        out["ARr"] = np.concatenate((base, extra[0, 192:]))
    return {name: out[name] for name in names}


def _ar_row(name, x):
    qrs, rep, q = _al_beats(x)
    extra = _ar_codes(qrs, rep, (name,))[name]
    suffix = _i_summary(np.tanh(rep/.1), q)[2] if len(q) else np.zeros(288)
    return np.concatenate((extra, block_H(x)[2], suffix))
