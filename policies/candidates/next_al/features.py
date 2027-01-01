"""AL. Register phase voltages within a strip before the synchronous projection."""

import numpy as np


def _al_offsets(x):
    """Estimate two endpoint errors per beat in units of one phase interval."""
    k, n, _ = x.shape
    if k < 5:
        return np.zeros((k, 2))
    y = x - x.mean(axis=1, keepdims=True)
    h = np.median(y, axis=0)
    h -= h.mean(axis=0)
    template = h.ravel()
    energy = template @ template
    if energy <= 1e-12:
        return np.zeros((k, 2))
    g = np.empty_like(h)
    g[1:-1] = .5*(h[2:]-h[:-2])
    g[0], g[-1] = h[1]-h[0], h[-1]-h[-2]
    t = np.arange(n)/(n-1)
    directions = g[:, :, None] * np.column_stack((1.-t, t))[:, None, :]
    directions -= directions.mean(axis=0)
    d = directions.reshape(-1, 2)
    d -= template[:, None] * ((template @ d)/energy)
    gram = d.T @ d
    rho = np.trace(gram)/144. + 1e-12
    errors = np.linalg.solve(gram + rho*np.eye(2), d.T @ (y-h).reshape(k, -1).T).T
    return np.clip(errors - np.median(errors, axis=0), -1., 1.)


def _al_interpolate(x, offsets):
    """Sample original, uncentered voltages with one common clock for all leads."""
    k, n, _ = x.shape
    j = np.arange(n)
    t = j/(n-1)
    phase = np.clip(j - (1.-t)*offsets[:, :1] - t*offsets[:, 1:], 0., n-1)
    left = phase.astype(int)
    right = np.minimum(left+1, n-1)
    fraction = (phase-left)[:, :, None]
    rows = np.arange(k)[:, None]
    return (1.-fraction)*x[rows, left] + fraction*x[rows, right]


def _al_measure(x, reference):
    # Keep AG's order of operations, including a common origin before centering.
    offset = x-x[:, :1]
    centered = (offset-offset.mean(axis=1, keepdims=True))/np.sqrt(x.shape[1])
    moment = (reference.swapaxes(1, 2) @ reference)/reference.shape[1]
    return np.median(centered @ moment, axis=0).ravel()


def _al_medians(qrs, rep):
    u = qrs / np.sqrt(np.mean(qrs ** 2, axis=2, keepdims=True) + .05 ** 2) / np.sqrt(12.)
    r = np.tanh(rep/.1)
    b = r/np.sqrt(1.+np.sum(r*r, axis=2, keepdims=True))
    return _al_measure(u, b), _al_measure(b, u)


def _al_match(base, registered, shifted, offsets, diagnostic=None):
    """Match both the block norm and the distance from AG, or fall back as a group."""
    same = base/np.sqrt(2.*(np.sum(base*base)+1./144.))
    k = len(offsets)
    target = np.sum(same*same)
    length = np.sqrt(target)
    a, b = np.linalg.norm(registered), np.linalg.norm(shifted)
    fallback = k < 5 or min(length, a, b) <= 1e-10
    if not fallback:
        u, v, w = same/length, registered/a, shifted/b
        c = u @ v
        p = v-c*u
        q = w-(u @ w)*u
        lp, lq = np.linalg.norm(p), np.linalg.norm(q)
        fallback = min(lp, lq) <= 1e-10
    if fallback:
        codes = (same, same, same)
    else:
        codes = (length*v, length*(c*u + lp*(q/lq)), length*(c*u-p))
    if diagnostic is not None:
        edge = (np.abs(offsets) == 1.).sum(axis=0)
        squares = np.sum(offsets*offsets, axis=0)
        absolute = np.sum(np.abs(offsets), axis=0)
        for i, code in enumerate(codes):
            diagnostic[i] = (k, fallback, *edge, target, np.sum(code*code),
                             np.sum((code-same)**2), *squares, *absolute)
    return (*codes, same)


def _al_codes(qrs, rep, names, diagnostic=None):
    widths = dict(AL=336, ALshift=336, ALflip=336, ALsame=336, ALq=192, ALr=144, ALoff=0)
    k = len(qrs)
    if (qrs.shape != (k, 16, 12) or rep.shape != (k, 12, 12)
            or not np.isfinite(qrs).all() or not np.isfinite(rep).all()):
        raise ValueError("Invalid AL voltage geometry")
    if any(key not in widths for key in names):
        raise ValueError("Unknown AL measurement")
    if diagnostic is not None:
        diagnostic.fill(0.)
    if not k:
        return {key: np.zeros(widths[key]) for key in names}
    baseline = _al_medians(qrs, rep)
    offsets = _al_offsets(qrs), _al_offsets(rep)
    registered = shifted = baseline
    if k >= 5:
        other = (np.arange(k)+k//2) % k
        registered = _al_medians(_al_interpolate(qrs, offsets[0]), _al_interpolate(rep, offsets[1]))
        shifted = _al_medians(_al_interpolate(qrs, offsets[0][other]), _al_interpolate(rep, offsets[1][other]))
    q, r = (_al_match(baseline[j], registered[j], shifted[j], offsets[j],
                      None if diagnostic is None else diagnostic[:, j]) for j in range(2))
    out = {"ALq": q[0], "ALr": r[0], "ALoff": np.empty(0)}
    for i, key in enumerate(("AL", "ALshift", "ALflip", "ALsame")):
        if key in names:
            out[key] = np.concatenate((q[i], r[i]))
    return {key: out[key] for key in names}


def _al_row(name, x):
    qrs, rep, q = _al_beats(x)
    extra = _al_codes(qrs, rep, (name,))[name]
    suffix = _i_summary(np.tanh(rep/.1), q)[2] if len(q) else np.zeros(288)
    return np.concatenate((extra, block_H(x)[2], suffix))
