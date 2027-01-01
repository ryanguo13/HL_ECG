"""AC. Within-component cross moments on groups of four consecutive PCA axes."""

import numpy as np


_AC_PAIRS = np.triu_indices(4, 1)
_AC_CROSS = ("AC", "ACshift", "ACabs", "ACrms")


def _ac_moments(u, q):
    """All ticks carry equal mass. Shift the weighted residual, never the posterior alone."""
    n = len(q)
    if n % 16 or not 80 <= n <= 384 or u.shape != (n, 24, 16) or q.shape != (n, 24):
        raise ValueError("Invalid AC beat windows or axes")
    diagonal = ((u * u - 1.) * q[:, :, None]).mean(0)
    v = u * np.sqrt(q)[:, :, None]
    # Batched 4-by-4 Gram matrices, one per component and consecutive axis group.
    a = np.ascontiguousarray(v.reshape(n, 96, 4).transpose(1, 0, 2))
    gram = a.transpose(0, 2, 1) @ a
    # Exchanging the two halves of each 16-tick beat is a cyclic shift by 8.
    shifted = a.transpose(0, 2, 1) @ a[:, np.arange(n) ^ 8]
    magnitude = np.abs(a)
    unsigned = magnitude.transpose(0, 2, 1) @ magnitude
    energy = np.diagonal(gram, axis1=1, axis2=2) / n
    i, j = _AC_PAIRS
    rms = np.sqrt(energy[:, i] * energy[:, j])
    cross = np.stack((gram[:, i, j] / n, shifted[:, i, j] / n, unsigned[:, i, j] / n, rms))
    return diagonal, cross.reshape(4, 24, 24)


def _ac_codes(patches, dictionary):
    """Store D0 once, followed by signed, shifted, absolute and RMS cross blocks."""
    if not len(patches):
        return np.zeros(2688)
    prior = dictionary["gmm_priors"]
    mu, var = dictionary["gmm_means"], dictionary["gmm_vars"]
    z = whiten(patches, dictionary["pca_mean"], dictionary["pca_whitening"])
    q = posterior(z, prior, mu, var)
    diagonal, cross = _ac_moments((z[:, None, :] - mu) / np.sqrt(var), q)
    return np.concatenate((_v_smooth(diagonal[None], prior).ravel(), _v_smooth(cross, prior).ravel()))


def _ac_blocks(codes, names):
    """Dispatch the stored measurements without renormalizing after centering or deletion."""
    d0 = codes[:, :384].reshape(len(codes), 24, 16)
    d = (d0 - d0.mean(2, keepdims=True)).reshape(len(codes), 384)
    result = {}
    for name in names:
        if name in _AC_CROSS:
            start = 384 + 576 * _AC_CROSS.index(name)
            result[name] = np.column_stack((d, codes[:, start:start + 576]))
        elif name == "ACraw":
            result[name] = codes[:, :960]
        elif name == "ACdiag":
            result[name] = d
        elif name == "ACcross":
            result[name] = codes[:, 384:960]
        elif name == "ACoff":
            result[name] = codes[:, :0]
        else:
            raise ValueError("Unexpected cross arm")
    return result


def _ac_features(name, x, patches, dictionary):
    full = _v_features("Vraw", x, patches, dictionary)
    codes = np.zeros((len(x), 2688))
    for i, wave in enumerate(x):
        slots = _p_slots(_f3_anchors(np.asarray(wave, dtype=np.float64, order="C"))[1])
        if 200 <= len(slots) < 980:
            take = slots.reshape(-1, 40)[:, :16].ravel()
            codes[i] = _ac_codes(patches[i][take], dictionary)
    return np.column_stack((full, _ac_blocks(codes, (name,))[name]))
