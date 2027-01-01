"""P. Separate mixture occupancy and centered residual scatter on a common grid."""

import numpy as np


def _p_slots(anchors):
    """O's complete 40-tick windows. Apply the common support rule before shifting."""
    if anchors is None or len(anchors) < 5:
        return np.empty(0, dtype=int)
    start = (np.asarray(anchors) - 50 + 2) // 5 - 8
    stop = np.minimum(np.r_[start[1:], 980], 980)
    keep = start[(start >= 0) & (start + 40 <= stop)]
    if len(keep) < 5:
        return np.empty(0, dtype=int)
    return (keep[:, None] + np.arange(40)).ravel()


def _p_moments(z, q, mu, var):
    """Mean Q, S and M without a full ticks-by-components-by-axes tensor."""
    n = len(z)
    count = q.sum(0)[:, None]
    scale = q.T @ (z * z) + count * mu**2
    energy = scale - 2 * mu * (q.T @ z)
    m = energy / (n * var)
    s = (energy / var - count) / n
    # A near cancellation in either subtraction is amplified by the power law.
    # Revisit only those component/axis pairs using explicit residuals.
    unstable = (energy < 1e-6 * scale) | (np.abs(s) * n * var < 1e-6 * (scale + count * var))
    if unstable.any():
        k, j = np.nonzero(unstable)
        square = np.square((z[:, j] - mu[k, j]) / np.sqrt(var[k, j]))
        weights = q[:, k]
        m[k, j] = (weights * square).mean(0)
        s[k, j] = (weights * (square - 1.)).mean(0)
    return count[:, 0] / n, s, m


def _p_power(raw, prior):
    """One independent norm for each row of one block."""
    x = raw / np.sqrt(prior if raw.ndim == 2 else prior[:, None])
    power = (np.sign(x) * np.sqrt(np.abs(x))).reshape(len(x), -1)
    return power / np.maximum(np.sqrt(np.sum(power**2, axis=1, keepdims=True)), 1e-12)


def _p_block(name, q, s, m, prior, echo, valid):
    """Q/S grids are in order: complete windows, full strip, cyclic +40 shift."""
    if name == "Pecho":
        return np.where(valid[:, None], echo, 0.)
    if name == "Pmix":
        return _p_power(m, prior)
    if name == "Pzero":
        return np.empty((len(q), 0))
    grid = 1 if name in ("Pwhole", "PfullS") else 2 if name == "Pshift" else 0
    if name in ("Pscatter", "PfullS"):
        return _p_power(s[:, grid], prior) / np.sqrt(2.)
    a = _p_power(q[:, grid], prior) / np.sqrt(2.)
    if name == "Pmass":
        return a
    if name == "Pwide":
        a = np.repeat(a / 4., 16, axis=1)
    b = _p_power(s[:, grid], prior) / np.sqrt(2.)
    return np.column_stack((a, b))


def _p_project(patches, slots, dictionary, grids=(0, 1, 2)):
    """Reuse one full-strip posterior across all requested sampling grids."""
    q = np.zeros((3, 24))
    s = np.zeros((3, 24, 16))
    m = np.zeros((24, 16))
    if len(slots):
        z = whiten(patches, dictionary["pca_mean"], dictionary["pca_whitening"])
        mu, var = dictionary["gmm_means"], dictionary["gmm_vars"]
        post = posterior(z, dictionary["gmm_priors"], mu, var)
        indices = (slots, slice(None), (slots + 40) % 980)
        for grid in grids:
            idx = indices[grid]
            q[grid], s[grid], energy = _p_moments(z[idx], post[idx], mu, var)
            if grid == 0:
                m = energy
    return q, s, m


def _p_features(name, x, patches, codes, dictionary):
    slots = [_p_slots(_f3_anchors(np.asarray(row, dtype=np.float64, order="C"))[1]) for row in x]
    valid = np.array([len(idx) > 0 for idx in slots])
    if name == "Pecho":
        return np.where(valid[:, None], codes[:, 384:], 0.)
    grid = 1 if name in ("Pwhole", "PfullS") else 2 if name == "Pshift" else 0
    parts = [_p_project(p, idx, dictionary, (grid,)) for p, idx in zip(patches, slots)]
    q, s, m = (np.stack(values) for values in zip(*parts))
    return _p_block(name, q, s, m, dictionary["gmm_priors"], codes[:, 384:], valid)
