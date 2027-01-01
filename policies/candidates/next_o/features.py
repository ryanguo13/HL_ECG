"""O. Repeatable and differing parts of posterior-weighted local energy."""

import numpy as np


def _o_windows(anchors):
    """Complete 40-bin windows on F1's grid, using all F3 centers for the cutoff."""
    if anchors is None:
        return np.empty((0, 40), dtype=int)
    start = (np.asarray(anchors) - 50 + 2) // 5 - 8
    stop = np.minimum(np.r_[start[1:], 980], 980)
    keep = (start >= 0) & (start + 40 <= stop)
    return start[keep, None] + np.arange(40)


def _o_direct(z, q, mu, var, pairings):
    """Explicit residuals for inputs prone to catastrophic cancellation."""
    n = len(z)
    a = z[:, None, :] - mu
    a *= np.sqrt(q)[:, :, None]
    a /= np.sqrt(var)
    out = [np.einsum("ijk,ijk->jk", a, a) / n]
    beats = a.reshape(-1, 40, 24, 16)
    for step, lag in pairings:
        b = np.roll(beats, (-step, -lag), axis=(0, 1)).reshape(a.shape)
        out.append(np.einsum("ijk,ijk->jk", a, b) / n)
        # M-C loses small differences of nearly identical beats. Use the
        # direct square instead, before the power transform magnifies error.
        b -= a
        out.append(np.einsum("ijk,ijk->jk", b, b) / (2 * n))
    return np.stack(out)


def _o_moments(z, q, mu, var, pairings):
    """Return M followed by (C, R) for each cyclic (beat, bin) displacement."""
    n = len(z)
    if n < 200:
        return np.zeros((1 + 2 * len(pairings), 24, 16))
    # Expand the products to avoid an N x 24 x 16 tensor in the common case.
    scale = q.T @ (z * z) + q.sum(axis=0)[:, None] * mu**2
    energy = scale - 2 * mu * (q.T @ z)
    if np.any(energy < 1e-6 * scale):
        return _o_direct(z, q, mu, var, pairings)
    out = [energy]
    root = np.sqrt(q)
    rows = np.arange(n).reshape(-1, 40)
    for step, lag in pairings:
        j = np.roll(rows, (-step, -lag), axis=(0, 1)).ravel()
        w = root * root[j]
        right = z[j]
        prod = w.T @ (z * right)
        linear = mu * (w.T @ (z + right))
        square = w.sum(axis=0)[:, None] * mu**2
        common = prod - linear + square
        diff = energy - common
        if (np.any(diff < 1e-6 * scale)
                or np.any(np.abs(common) < 1e-6 * (np.abs(prod) + np.abs(linear) + square))):
            return _o_direct(z, q, mu, var, pairings)
        out.extend((common, diff))
    return np.stack(out) / (n * var)


def _o_normalize(moments, priors):
    """Power transform and one joint L2 norm over only the retained blocks."""
    scaled = moments / np.sqrt(priors[:, None])
    power = np.sign(scaled) * np.sqrt(np.abs(scaled))
    flat = power.reshape(*power.shape[:-3], -1)
    return flat / np.maximum(np.sqrt(np.sum(flat * flat, axis=-1, keepdims=True)), 1e-12)
