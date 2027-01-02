"""AN. Contrast phase voltages using the opposite segment's lead graph."""

import numpy as np


def _an_graphs(window):
    """Pool interval energies before normalizing. Empty leads have no incident edges."""
    mass = np.sum(np.diff(window, axis=1)**2, axis=0).T
    energy = mass.sum(axis=1)
    total = energy.sum()
    use = energy > 1.e-12
    p = np.divide(mass, energy[:, None], where=use[:, None], out=np.zeros_like(mass))
    a = np.where(use, energy/(energy+total/144.+1.e-12), 0.)
    centroid = p @ (np.arange(p.shape[1])/(p.shape[1]-1))
    flat = np.zeros_like(p)
    flat[:, 0], flat[:, -1] = use-centroid, centroid
    cdf = np.cumsum(np.stack((p, flat)), axis=2)[:, :, :-1]
    distance = np.sqrt(np.mean((cdf[:, :, None]-cdf[:, None, :])**2, axis=3))
    w, simple = distance * (a[:, None]*a[None, :])
    graphs = np.stack((w, np.roll(w, (6, 6), axis=(0, 1)), simple))
    if total <= 1.e-12:
        graphs.fill(0.)
    return graphs, energy, centroid, p, flat, a


def _an_block(voltage, reference, diagnostic=None):
    graphs, energy, centroid, _, _, _ = _an_graphs(reference)
    laplacians = (np.eye(12)*graphs.sum(axis=2)[:, :, None]-graphs)/11.
    h = np.median(voltage, axis=0)
    raw = (h @ laplacians).reshape(3, -1)
    norms = np.linalg.norm(raw, axis=1)
    fallback = np.min(norms) <= 1.e-10
    if fallback:
        codes = np.zeros_like(raw)
    else:
        main = raw[0]/np.sqrt(2.*(norms[0]**2+1./144.))
        codes = np.vstack((main, raw[1:]/norms[1:, None]*np.linalg.norm(main)))
    if diagnostic is not None:
        diagnostic[:, :3] = len(voltage), fallback, energy.sum() <= 1.e-12
        diagnostic[:, 3:7] = np.column_stack((norms, np.full(3, codes[0]@codes[0]),
                                               np.sum(codes*codes, axis=1),
                                               np.sum((codes-codes[0])**2, axis=1)))
        diagnostic[:, 7:19] = energy
        diagnostic[:, 19:31] = centroid
        i, j = np.triu_indices(12, 1)
        diagnostic[:, 31:] = graphs[:, i, j]
    return codes


def _an_products(qrs, rep, diagnostic=None):
    """Use full AL-aligned voltages for morphology, with no cross-window differences."""
    k = len(qrs)
    if (qrs.shape != (k, 16, 12) or rep.shape != (k, 12, 12)
            or not np.isfinite(qrs).all() or not np.isfinite(rep).all()):
        raise ValueError("Invalid AN voltage geometry")
    if k < 5:
        if diagnostic is not None:
            diagnostic.fill(0.)
            diagnostic[..., 0] = k
            diagnostic[..., 1] = k > 0
        return np.zeros((3, 336))
    u = qrs/np.sqrt(np.sum(qrs*qrs, axis=2, keepdims=True)+12.*.05**2)
    z = np.tanh(rep/.1)
    v = z/np.sqrt(1.+np.sum(z*z, axis=2, keepdims=True))
    q = _an_block(u, rep[:, :6], None if diagnostic is None else diagnostic[:, 0])
    r = _an_block(v, qrs[:, -8:], None if diagnostic is None else diagnostic[:, 1])
    return np.column_stack((q, r))


def _an_codes(qrs, rep, names, diagnostic=None):
    keys = ("AN", "ANturn", "ANflat", "ANbase", "ANq", "ANr", "ANoff")
    if any(name not in keys for name in names):
        raise ValueError("Unknown AN measurement")
    base = _al_codes(qrs, rep, ("AL",))["AL"]
    if len(qrs) >= 5:
        qrs = _al_interpolate(qrs, _al_offsets(qrs))
        rep = _al_interpolate(rep, _al_offsets(rep))
    extra = _an_products(qrs, rep, diagnostic)
    out = {"ANbase": base, "ANoff": np.empty(0)}
    for i, name in enumerate(keys[:3]):
        if name in names:
            out[name] = np.concatenate((base, extra[i]))
    if "ANq" in names:
        out["ANq"] = np.concatenate((base, extra[0, :192]))
    if "ANr" in names:
        out["ANr"] = np.concatenate((base, extra[0, 192:]))
    return {name: out[name] for name in names}


def _an_row(name, x):
    qrs, rep, q = _al_beats(x)
    extra = _an_codes(qrs, rep, (name,))[name]
    suffix = _i_summary(np.tanh(rep/.1), q)[2] if len(q) else np.zeros(288)
    return np.concatenate((extra, block_H(x)[2], suffix))
