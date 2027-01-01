"""Seed scores with waveform-conditioned residual correction."""

import numpy as np
from scipy.signal import find_peaks
from scipy.special import expit

from policies.seed_v0.inference import FEATURE_NAMES, _kernel, _single


INCLUDE_SCORE_PAIRS = True
BASE_DIM = len(FEATURE_NAMES)
REVIEW_NAMES = (
    "width_100ms", "voltage_mv", "qrs_t_cos", "missing", "v1_v3_negative_fraction",
    "mi_width", "cd_width", "cd_width_cos", "sttc_cos", "hyp_voltage", "norm_voltage",
)
if INCLUDE_SCORE_PAIRS:
    REVIEW_NAMES += ("mi_cd", "sttc_cd", "hyp_sttc")
FEATURE_NAMES += tuple("f5." + name for name in REVIEW_NAMES)


def gates(x, weight):
    """Estimate width, amplitude and direction proxies from a median complex."""
    missing = np.array([0., 0., 0., 1., 0.])
    keep = weight >= 0.5
    if keep.sum() < 3:
        return missing
    # Reject the largest squared slope at every sample to suppress single-lead spikes.
    a = np.asarray(x[keep], dtype=np.float64)
    energy = np.square(a[:, 6:] - a[:, :-6])
    power = (energy.sum(axis=0) - energy.max(axis=0)) / (len(a) - 1)
    envelope = np.convolve(power, np.ones(15) / 15, mode="same")
    mid, upper = len(power) // 2, int(0.99 * len(power))
    noise, high = np.partition(envelope, (mid, upper))[[mid, upper]]
    peaks = find_peaks(envelope, height=max(0.01**2, 5 * noise, 0.15 * high),
                       distance=125)[0] + 3
    peaks = peaks[(peaks >= 95) & (peaks + 180 < a.shape[1])]
    if len(peaks) < 3:
        return missing

    # 500 Hz. Reference each beat to an early pre-complex segment.
    beats = a[:, peaks[:, None] + np.arange(-95, 181)]
    beats -= beats[:, :, :25].mean(axis=-1, keepdims=True)
    wave = np.median(beats, axis=1)
    qrs = wave[:, 35:156]  # +/-120 ms about the slope anchor
    amplitude = np.sqrt(np.mean(qrs**2, axis=0))
    if amplitude.max() < 0.03:
        return missing
    # Span of the central 96% of the noise-subtracted multi-lead slope mass.
    slope = np.sqrt(np.mean(np.square(wave[:, 4:] - wave[:, :-4]), axis=0))
    motion = slope[33:154]
    floor = max(0.06 * motion.max(), 2 * np.median(slope[:21]))
    mass = np.cumsum(np.maximum(motion - floor, 0))
    if mass[-1] < 0.02:
        return missing
    left, right = np.searchsorted(mass, mass[-1] * np.array([0.02, 0.98]))
    width = (right - left + 1) * 2 / 100
    voltage = np.sqrt(np.mean(np.ptp(qrs, axis=1)**2))

    # The direction proxy uses the dominant QRS vector and a late mean vector.
    # Shorten the averaging interval in fast rhythms to avoid the next complex.
    depol = qrs[:, amplitude.argmax()]
    stop = min(170, int(0.8 * np.median(np.diff(peaks))))
    repol = wave[:, 95 + 75:95 + stop].mean(axis=1)
    denom = np.linalg.norm(depol) * np.linalg.norm(repol)
    cosine = float(depol @ repol / denom) if denom > 1e-6 else 0.
    leads = np.flatnonzero(keep)
    chest = qrs[(leads >= 6) & (leads <= 8)]
    if len(chest):
        negative = np.maximum(0, -chest.min(axis=1)).sum()
        positive = np.maximum(0, chest.max(axis=1)).sum()
        fraction = negative / max(negative + positive, 0.01)
    else:
        fraction = 0.5
    return np.array([width, voltage, cosine, 0., fraction])


def features_batch(x):
    """Extract the fixed first-stage matrix and five physical observations once."""
    if x.ndim != 3 or x.shape[1:] != (12, 5000) or x.dtype.kind != "f":
        raise ValueError("Expected floating (N, 12, 5000) ECGs")
    base = np.empty((len(x), BASE_DIM))
    physical = np.empty((len(x), 5))
    for i in range(0, len(x), 4):
        rows = x[i:i + 4]
        base[i:i + 4], checks = _kernel(rows)
        for j, row in enumerate(rows):
            physical[i + j] = gates(row, checks["weight"][j])
    return base, physical


def review_design(physical, scores):
    """(..., n, 5) seed scores to (..., n, k+1), with intercept last."""
    width, voltage, cosine = physical.T[:3]
    norm, mi, sttc, cd, hyp = np.moveaxis(np.clip(scores, 0., 1.), -1, 0)
    out = np.empty((*scores.shape[:-2], len(REVIEW_NAMES) + 1, scores.shape[-2]))
    out[..., :5, :] = physical.T
    out[..., 5, :] = mi * width
    out[..., 6, :] = cd * width
    out[..., 7, :] = out[..., 6, :] * cosine
    out[..., 8, :] = sttc * cosine
    out[..., 9, :] = hyp * voltage
    out[..., 10, :] = norm * voltage
    if INCLUDE_SCORE_PAIRS:
        out[..., 11, :] = mi * cd
        out[..., 12, :] = sttc * cd
        out[..., 13, :] = hyp * sttc
    out[..., -1, :] = 1.
    return out.swapaxes(-1, -2)


class Predictor:
    def __init__(self, artifact):
        self._coef = artifact["coef"]
        self._first_bias = artifact["first_bias"]
        self._bias = artifact["bias"]
        self._slope = artifact["slope"]
        self._offset = artifact["offset"]
        if (self._coef.shape != (len(FEATURE_NAMES), 5)
                or any(a.shape != (5,) for a in
                       (self._first_bias, self._bias, self._slope, self._offset))):
            raise ValueError("Incompatible F5 parameter shapes")

    def observe(self, x):
        matrix, checks = _kernel(_single(x))
        quality = {key: value[0] for key, value in checks.items()}
        physical = gates(x, quality["weight"])
        linear = matrix[0] @ self._coef[:BASE_DIM]
        scores = linear + self._first_bias
        review = review_design(physical[None, :], scores[None, :])[0, :-1]
        raw = linear + self._bias + review @ self._coef[BASE_DIM:]
        return np.concatenate((matrix[0], review)), raw, quality

    def raw_scores(self, x):
        return self.observe(x)[1]

    def predict_proba(self, x):
        return expit(self.raw_scores(x) * self._slope + self._offset)
