"""Waveform-only seed. All scales are fixed in mV or Hz, independent of fit."""

import numpy as np
from scipy.fft import rfft
from scipy.special import expit


INCLUDE_CORRELATIONS = True
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
_STATS = ("rms", "mean_abs", "peak", "trough", "rise", "fall", "diff_rms",
          "energy_balance", "log_kurtosis")
_EDGES = (0.5, 2.5, 5, 8, 12, 18, 25, 35, 45, 55, 100)
_BINS = np.array([int(hz * 10) for hz in _EDGES])  # 10 seconds, 0.1 Hz per bin
_BANDS = tuple(f"log_power_{a}_{b}Hz" for a, b in zip(_EDGES, _EDGES[1:]))
FEATURE_NAMES = tuple(f"{lead}.{key}" for lead in LEADS for key in _STATS + _BANDS)
if INCLUDE_CORRELATIONS:
    _I, _J = np.triu_indices(12, k=1)
    FEATURE_NAMES += tuple(f"corr.{LEADS[i]}.{LEADS[j]}" for i, j in zip(_I, _J))


def _rms(x):
    return np.sqrt(np.mean(x * x, axis=-1))


def _inspect(x):
    """Return DC-centered signals and per-lead quality arrays for a small block."""
    x = np.asarray(x, dtype=np.float64, order="C")
    if not np.isfinite(x).all():
        raise ValueError("Non-finite ECG")
    lo, hi = x.min(axis=-1), x.max(axis=-1)
    extreme = (lo < -8) | (hi > 8)
    flat = (hi - lo) < 0.025
    # Repeated extrema 10 ms apart, occupying at least 1% of the strip.
    left = x[..., :-5]
    rail = (left == lo[..., None]) | (left == hi[..., None])
    clipped = ~flat & (np.count_nonzero(rail & (left == x[..., 5:]), axis=-1) >= 50)
    if extreme.any():
        x = np.clip(x, -8, 8)
    x = x - x.mean(axis=-1, keepdims=True)

    # Smallest discrepancy in the applicable Einthoven / Goldberger
    # identities. A single faulty lead need not suppress its intact peers.
    a, b, c, r, l, f = x[:, :6].transpose(1, 0, 2)
    tri, aug = _rms(a + c - b), _rms(r + l + f)
    er = _rms(r + (a + b) / 2)
    el = _rms(l - (a - c) / 2)
    ef = _rms(f - (b + c) / 2)
    residual = np.zeros_like(lo)
    residual[:, 0] = np.minimum(tri, 2 * np.minimum(er, el))
    residual[:, 1] = np.minimum(tri, 2 * np.minimum(er, ef))
    residual[:, 2] = np.minimum(tri, 2 * np.minimum(el, ef))
    residual[:, 3:6] = np.minimum(aug[:, None], np.stack((er, el, ef), axis=-1))
    # Soft attenuation beyond 50 microvolts RMS. Keep chest leads independent.
    weight = np.maximum(0.25, 0.05 / np.maximum(0.05, residual))
    weight[clipped] *= 0.25
    weight[flat | extreme] = 0.0
    return x, {"flat": flat, "extreme": extreme, "clipped": clipped,
               "limb_residual_mv": residual, "weight": weight}


def _kernel(x):
    x, checks = _inspect(x)
    w = checks["weight"]
    # Remove local DC for amplitude statistics without changing voltage gain.
    blocks = x.reshape(len(x), 12, 10, 500)
    blocks = blocks - blocks.mean(axis=-1, keepdims=True)
    z = blocks.reshape(x.shape)
    dz = np.diff(blocks, axis=-1)
    energy = z * z
    var = energy.mean(axis=-1)
    floor = var + 0.005 ** 2
    magnitude = np.abs(z)
    stats = np.stack((
        np.sqrt(var) / 0.25,
        magnitude.mean(axis=-1) / 0.15,
        blocks.max(axis=-1).mean(axis=-1),
        blocks.min(axis=-1).mean(axis=-1),
        dz.max(axis=-1).mean(axis=-1) / 0.1,
        dz.min(axis=-1).mean(axis=-1) / 0.1,
        _rms(dz.reshape(len(x), 12, -1)) / 0.025,
        (z * magnitude).mean(axis=-1) / floor,
        np.log1p((energy * energy).mean(axis=-1) / (floor * floor)),
    ), axis=-1)

    # One-sided integrated power in mV² on half-open bands. A fixed
    # 10 microvolt reference compresses the range without per-lead whitening.
    spec = rfft(x, axis=-1, norm="forward", workers=1)[..., :_BINS[-1]]
    power = np.add.reduceat(np.abs(spec) ** 2, _BINS[:-1], axis=-1) * 2
    bands = np.log1p(power / 0.01 ** 2)
    per_lead = np.concatenate((stats, bands), axis=-1) * w[..., None]
    base = per_lead.reshape(len(x), -1)
    if not INCLUDE_CORRELATIONS:
        return base, checks
    scale = np.divide(w, np.sqrt(var * z.shape[-1]), out=np.zeros_like(w), where=var > 0)
    gram = z @ z.swapaxes(1, 2)
    corr = gram[:, _I, _J] * scale[:, _I] * scale[:, _J]
    return np.concatenate((base, corr), axis=1), checks


def _single(x):
    x = np.asarray(x)
    if x.shape != (12, 5000) or x.dtype.kind != "f":
        raise ValueError("Expected a floating (12, 5000) ECG")
    return x[None, ...]


def quality(x):
    """Return 12-element masks, limb RMS residuals (zero on V1–V6), and weights."""
    checks = _inspect(_single(x))[1]
    return {name: value[0] for name, value in checks.items()}


def features(x):
    return _kernel(_single(x))[0][0]


def features_batch(X):
    """Use the single-record feature kernel in bounded blocks, conserving RAM."""
    if X.ndim != 3 or X.shape[1:] != (12, 5000) or X.dtype.kind != "f":
        raise ValueError("Expected floating (N, 12, 5000) ECGs")
    out = np.empty((len(X), len(FEATURE_NAMES)), dtype=np.float64)
    for i in range(0, len(X), 4):
        out[i:i + 4] = _kernel(X[i:i + 4])[0]
    return out


class Predictor:
    def __init__(self, artifact):
        self._coef = artifact["coef"]
        self._bias = artifact["bias"]
        self._slope = artifact["slope"]
        self._offset = artifact["offset"]
        if (self._coef.shape != (len(FEATURE_NAMES), 5)
                or any(a.shape != (5,) for a in (self._bias, self._slope, self._offset))):
            raise ValueError("Incompatible seed parameter shapes")

    def observe(self, x):
        """Share the exact forward pass with the development error ledger."""
        matrix, checks = _kernel(_single(x))
        z = matrix[0]
        scores = z @ self._coef + self._bias
        return z, scores, {name: value[0] for name, value in checks.items()}

    def raw_scores(self, x):
        return self.observe(x)[1]

    def predict_proba(self, x):
        return expit(self.raw_scores(x) * self._slope + self._offset)
