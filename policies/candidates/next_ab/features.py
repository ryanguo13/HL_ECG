"""AB. Signed differences of posterior moments at mirrored within-beat ticks."""

import numpy as np


def _ab_reduce(r, names):
    """All eight mirror pairs on every beat carry equal weight."""
    pairs = (r[:, 15:7:-1] - r[:, :8]).reshape(-1, r.shape[-1])
    a = np.abs(pairs).mean(0)
    m = pairs.mean(0)
    rows = []
    for name in names:
        if name in ("AB", "ABalt"):
            v = m
            if name == "ABalt":
                alt = pairs.reshape(len(r), 8, -1).copy()
                alt[:, (0, 3, 5, 6)] *= -1.
                v = alt.reshape(pairs.shape).mean(0)
            rows.append(v * np.divide(abs(v), a, out=np.zeros_like(a), where=a > 0.))
        elif name == "ABabs":
            rows.append(a)
        elif name == "ABmean":
            rows.append(m)
        elif name == "ABpool":
            rows.append(r.reshape(-1, r.shape[-1]).mean(0))
        else:
            raise ValueError("Unexpected direction code")
    return np.stack(rows)


def _ab_codes(patches, dictionary, names):
    """Input is the first 16 descriptors of each complete P window, in beat order."""
    if len(patches) == 0:
        return np.zeros((len(names), 408))
    if len(patches) % 16 or not 5 <= len(patches) // 16 <= 24:
        raise ValueError("Invalid direction windows")
    prior = dictionary["gmm_priors"]
    mu, var = dictionary["gmm_means"], dictionary["gmm_vars"]
    z = whiten(patches, dictionary["pca_mean"], dictionary["pca_whitening"])
    q = posterior(z, prior, mu, var)
    r = np.empty((len(q), 408))
    r[:, :24] = q
    s = r[:, 24:].reshape(-1, 24, 16)
    np.subtract(z[:, None, :], mu, out=s)
    s /= np.sqrt(var)
    np.square(s, out=s)
    s -= 1.
    s *= q[:, :, None]
    values = _ab_reduce(r.reshape(-1, 16, 408), names)
    return np.column_stack((_v_smooth(values[:, :24], prior),
                            _v_smooth(values[:, 24:].reshape(-1, 24, 16), prior)))


def _ab_features(name, x, patches, dictionary):
    full = _v_features("Vraw", x, patches, dictionary)
    arm = "AB" if name in ("ABq", "ABs") else name
    extra = np.zeros((len(x), 408))
    for i, wave in enumerate(x):
        slots = _p_slots(_f3_anchors(np.asarray(wave, dtype=np.float64, order="C"))[1])
        if 200 <= len(slots) < 980:
            take = slots.reshape(-1, 40)[:, :16].ravel()
            extra[i] = _ab_codes(patches[i][take], dictionary, (arm,))[0]
    if name == "ABq":
        extra = extra[:, :24]
    elif name == "ABs":
        extra = extra[:, 24:]
    return np.column_stack((full, extra))
