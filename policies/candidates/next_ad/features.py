"""AD. Separate posterior mean products from within-record cross fluctuations."""

import numpy as np


_AD_PAIRS = np.triu_indices(4, 1)


def _ad_moments(u, q):
    """Return the raw diagonal and L, W, shifted W, and the unseparated moment."""
    n = len(q)
    if n % 16 or not 80 <= n <= 384 or u.shape != (n, 24, 16) or q.shape != (n, 24):
        raise ValueError("Invalid AD beat windows or axes")
    diagonal = ((u * u - 1.) * q[:, :, None]).mean(0)
    peak = q.max(axis=0)
    scaled = q / np.where(peak > 0., peak, 1.)
    # A supported component has at least one unit weight after rescaling.
    mean = np.einsum("tk,tkj->kj", scaled, u) / np.maximum(scaled.sum(0), 1.)[:, None]
    mass = q.sum(0)[:, None]
    i, j = _AD_PAIRS
    center = mean.reshape(24, 4, 4)
    a = (mass / n) * (center[:, :, i] * center[:, :, j]).reshape(24, 24)
    r = (u - mean) * np.sqrt(q)[:, :, None]
    rows = np.ascontiguousarray(r.reshape(n, 96, 4).transpose(1, 0, 2))
    gram = rows.transpose(0, 2, 1) @ rows
    # XOR by eight swaps the two halves within each 16-tick beat.
    shifted = rows.transpose(0, 2, 1) @ rows[:, np.arange(n) ^ 8]
    b = gram[:, i, j].reshape(24, 24) / n
    bs = shifted[:, i, j].reshape(24, 24) / n
    fallback = a / (mass + 1.)
    return diagonal, np.stack((mass / (mass + 1.) * a, b + fallback, bs + fallback, a + b))


def _ad_codes(patches, dictionary):
    if not len(patches):
        return np.zeros(2688)
    prior = dictionary["gmm_priors"]
    mu, var = dictionary["gmm_means"], dictionary["gmm_vars"]
    z = whiten(patches, dictionary["pca_mean"], dictionary["pca_whitening"])
    q = posterior(z, prior, mu, var)
    diagonal, cross = _ad_moments((z[:, None, :] - mu) / np.sqrt(var), q)
    d = _v_smooth(diagonal[None], prior).reshape(24, 16)
    d -= d.mean(1, keepdims=True)
    # G already divides by sqrt(2). Each cross block carries half of that energy.
    return np.concatenate((d.ravel(), _v_smooth(cross, prior).ravel() / np.sqrt(2.)))


def _ad_blocks(codes, names):
    """D, U, V, shifted V and C/sqrt(2) are each stored only once."""
    d, v = codes[:, :384], codes[:, 960:1536]
    shifted, duplicate = codes[:, 1536:2112], codes[:, 2112:]
    result = {}
    for name in names:
        if name == "AD":
            result[name] = codes[:, :1536]
        elif name == "ADshift":
            result[name] = np.column_stack((codes[:, :960], shifted))
        elif name == "ADdup":
            result[name] = np.column_stack((d, duplicate, duplicate))
        elif name == "ADmean":
            result[name] = codes[:, :960]
        elif name == "ADcov":
            result[name] = np.column_stack((d, v))
        elif name == "ADnoD":
            result[name] = codes[:, 384:1536]
        elif name == "ADoff":
            result[name] = codes[:, :0]
        else:
            raise ValueError("Unexpected conditional arm")
    return result


def _ad_features(name, x, patches, dictionary):
    full = _v_features("Vraw", x, patches, dictionary)
    codes = np.zeros((len(x), 2688))
    for i, wave in enumerate(x):
        slots = _p_slots(_f3_anchors(np.asarray(wave, dtype=np.float64, order="C"))[1])
        if 200 <= len(slots) < 980:
            take = slots.reshape(-1, 40)[:, :16].ravel()
            codes[i] = _ad_codes(patches[i][take], dictionary)
    return np.column_stack((full, _ad_blocks(codes, (name,))[name]))
