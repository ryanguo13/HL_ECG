"""F4. Analytic wavelet scattering and log-covariances of real band signals."""

import numpy as np
from scipy.fft import ifft as _f4_ifft, rfft as _f4_rfft


INCLUDE_SECOND_ORDER = True
F4_LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
F4_HZ = (1.5, 3, 6, 12, 24, 36)
F4_REFERENCE = 0.010  # mV, also the isotropic noise floor for each band
F4_I, F4_J = np.triu_indices(12)
F4_SCALE = np.where(F4_I == F4_J, 1.0, np.sqrt(2.0))


def _f4_bank(centres, bins, first_bin):
    """DC-corrected Morlet responses on positive 0.1 Hz bins, unit peak gain."""
    f = np.arange(bins) / 10
    centre = np.array(centres)[:, None]
    sigma = centre / 3
    bump = np.exp(-0.5 * ((f - centre) / sigma) ** 2)
    dc = np.exp(-4.5)
    bump -= dc * np.exp(-0.5 * (f / sigma) ** 2)
    bump[:, :first_bin] = 0
    # Double positive frequencies to recover the analytic amplitude in mV.
    return (2 / (1 - dc * dc)) * bump[:, None, :]


# Exclude baseline drift below 0.5 Hz and mains at 50/60 Hz.
F4_FIRST = _f4_bank(F4_HZ, 451, 5)
EXTRA_NAMES: tuple[str, ...] = (
    tuple(f"f4.logcov.{f}Hz.{F4_LEADS[i]}.{F4_LEADS[j]}"
          for f in F4_HZ for i, j in zip(F4_I, F4_J))
    + tuple(f"f4.s1.{f}Hz.{lead}" for f in F4_HZ for lead in F4_LEADS)
)
if INCLUDE_SECOND_ORDER:
    # Keep carriers at least twice the modulation frequency. Use a separate
    # time grid per octave, with the upper cutoff seven sigmas above centre.
    F4_SECOND = tuple(
        (m, np.searchsorted(F4_HZ, 2 * m), n, _f4_bank([m], n // 2 + 1, 1))
        for m, n in ((0.75, 50), (1.5, 100), (3, 200), (6, 400), (12, 800))
    )
    EXTRA_NAMES += tuple(f"f4.s2.{f}Hz.{m}Hz.{lead}"
                         for m, start, n, bank in F4_SECOND
                         for f in F4_HZ[start:] for lead in F4_LEADS)


def _f4_logcov(bands):
    # Parseval for the real part of each analytic signal. No DC or Nyquist
    # terms, so the real-signal covariance is half the real analytic Gram.
    z = bands.view(np.float64)
    cov = (z @ z.swapaxes(1, 2)) * (0.5 / F4_REFERENCE ** 2)
    values, axes = np.linalg.eigh(cov + np.eye(12))
    logcov = (axes * np.log(values)[:, None, :]) @ axes.swapaxes(1, 2)
    # Frobenius-isometric vectorization of the symmetric matrix logarithm.
    return (logcov[:, F4_I, F4_J] * F4_SCALE).ravel()


def _f4_quality(x):
    """Standalone fallback. The joint policy passes the seed's full gate."""
    lo, hi = x.min(axis=1), x.max(axis=1)
    left = x[:, :-5]
    rail = (left == lo[:, None]) | (left == hi[:, None])
    clipped = np.count_nonzero(rail & (left == x[:, 5:]), axis=1) >= 50
    weight = np.where(clipped, 0.25, 1.0)
    weight[(lo < -8) | (hi > 8) | (hi < lo + 0.025)] = 0
    return weight


def extra_features(x: np.ndarray, *, weight=None) -> np.ndarray:
    """One 10 s, 500 Hz strip. All amplitude references are fixed in mV."""
    x = np.asarray(x)
    if x.shape != (12, 5000) or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError("Expected a finite floating (12, 5000) ECG")
    x = np.asarray(x, dtype=np.float64, order="C")
    if weight is None:
        weight = _f4_quality(x)
    weight = np.asarray(weight, dtype=np.float64)
    if weight.shape != (12,) or not ((weight >= 0) & (weight <= 1)).all():
        raise ValueError("Expected twelve lead weights in [0, 1]")
    # Zero gated leads before computing the joint covariance. The bank
    # removes the DC component and the clip bounds every FFT input.
    clean = np.clip(x, -8, 8)
    clean *= weight[:, None]
    spec = _f4_rfft(clean, norm="forward", workers=1)
    bands = spec[:, :451] * F4_FIRST
    # Only 0..45 Hz are occupied, so a 100 Hz grid suffices for the modulus.
    envelope = np.abs(_f4_ifft(bands, n=1000, norm="forward", workers=1))
    first = envelope.mean(axis=-1)
    parts = [_f4_logcov(bands), np.log1p(first / F4_REFERENCE).ravel()]
    if INCLUDE_SECOND_ORDER:
        mod = _f4_rfft(envelope, norm="forward", workers=1)
        for m, start, n, bank in F4_SECOND:
            response = mod[start:, :, :n // 2 + 1] * bank
            second = np.abs(_f4_ifft(response, n=n, norm="forward", workers=1)).mean(axis=-1)
            # The floor prevents weak or absent bands from dominating.
            parts.append((second / (first[start:] + F4_REFERENCE)).ravel())
    return np.concatenate(parts)
