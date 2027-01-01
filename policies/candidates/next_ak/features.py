"""AK. Shrink the synchronous median along directions of whole-beat variation."""

import numpy as np


def _ak_shift(l):
    i, j = np.divmod(np.arange(l.shape[1]), 12)
    delta = 7*i+5*j+3*i*j+i*i+2*j*j
    rows = (np.arange(len(l))[:, None]+delta) % len(l)
    return np.take_along_axis(l, rows, axis=0)


def _ak_scatter(w):
    """Clip whole residuals at their median length. Keep their directions intact."""
    distance = np.sqrt(np.sum(w*w, axis=1))
    gain = np.divide(np.median(distance), distance, out=np.zeros_like(distance), where=distance > 0)
    return w*np.minimum(1., gain[:, None])/np.sqrt(len(w))


def _ak_pool(w, names, diagnostic=None):
    k = len(w)
    h = np.median(w, axis=0).ravel()
    center = np.sum(h*h)
    baseline = h/np.sqrt(2.*(center+1./144.))
    target = np.sum(baseline*baseline)
    out = {"AKsame": baseline}
    if k >= 5:
        l = _ak_scatter(w.reshape(k, -1)-h)
        diag = np.sum(l*l, axis=0)
        trace = np.sum(diag)
        rho = trace+1./144.
    for i, key in enumerate(("AK", "AKshift", "AKdiag")):
        if key not in names:
            continue
        marginal = diagonal = trace_error = residual = 0.
        if k < 5:
            trace = 0.
            a = h
            code = baseline
        else:
            if key == "AKdiag":
                a = h/(1.+diag/rho)
                if diagnostic is not None:
                    residual = np.max(abs(a+a*diag/rho-h))
            else:
                z = _ak_shift(l) if key == "AKshift" else l
                a = h-z.T @ np.linalg.solve(rho*np.eye(k)+z @ z.T, z @ h)
                if diagnostic is not None:
                    residual = np.max(abs(a+z.T @ (z @ a)/rho-h))
                    if key == "AKshift":
                        marginal = np.max(abs(np.sort(z, axis=0)-np.sort(l, axis=0)))
                        diagonal = np.max(abs(np.sum(z*z, axis=0)-diag))
                        trace_error = abs(np.sum(z*z)-trace)
            code = a*np.sqrt(target/np.sum(a*a)) if center else np.zeros_like(h)
        out[key] = code
        if diagnostic is not None:
            diagnostic[i] = (k, trace, center, np.sum(a*a), target, np.sum(code*code),
                             np.sum((code-baseline)**2), marginal, diagonal, trace_error, residual)
    return out


def _ak_block(x, ref, names, diagnostic):
    # Match AG's operation order exactly, including subtraction of a common origin.
    offset = x-x[:, :1]
    c = (offset-offset.mean(axis=1, keepdims=True))/np.sqrt(x.shape[1])
    moment = (ref.swapaxes(1, 2) @ ref)/ref.shape[1]
    return _ak_pool(c @ moment, names, diagnostic)


def _ak_codes(u, r, names, diagnostic=None):
    widths = {"AK": 336, "AKshift": 336, "AKdiag": 336, "AKsame": 336,
              "AKq": 192, "AKr": 144, "AKoff": 0}
    if (u.ndim != 3 or u.shape[1:] != (16, 12) or r.shape != (len(u), 12, 12)
            or not np.isfinite(u).all() or not np.isfinite(r).all()):
        raise ValueError("Invalid AK trajectory geometry")
    if any(k not in widths for k in names):
        raise ValueError("Unknown AK measurement")
    if diagnostic is not None:
        diagnostic.fill(0.)
    if not len(u):
        return {k: np.zeros(widths[k]) for k in names}
    b = r/np.sqrt(1.+np.sum(r*r, axis=2, keepdims=True))
    q_names = tuple("AK" if k == "AKq" else k for k in names if k != "AKr")
    r_names = tuple("AK" if k == "AKr" else k for k in names if k != "AKq")
    q = _ak_block(u, b, q_names, None if diagnostic is None else diagnostic[:, 0])
    rep = _ak_block(b, u, r_names, None if diagnostic is None else diagnostic[:, 1])
    out = {}
    for k in names:
        if k == "AKoff":
            out[k] = np.empty(0)
        elif k == "AKq":
            out[k] = q["AK"]
        elif k == "AKr":
            out[k] = rep["AK"]
        else:
            out[k] = np.concatenate((q[k], rep[k]))
    return out


def _ak_row(name, x):
    u, r, q = _ak_beats(x)
    extra = _ak_codes(u, r, (name,))[name]
    suffix = _i_summary(r, q)[2] if len(q) else np.zeros(288)
    return np.concatenate((extra, block_H(x)[2], suffix))
