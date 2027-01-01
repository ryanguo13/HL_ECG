"""I. Repolarization phases and beatwise coupling to the signed QRS peak."""

import numpy as np

from policies.candidates.next_a.features import _a_bounds, _a_detect, _a_smooth


def _i_windows(centers, bounds):
    """Use all detected centers for RR and next-beat limits, then reject windows."""
    rr = np.full(len(centers), 500.)
    if len(centers) > 1:
        rr[:-1] = np.diff(centers)
        rr[-1] = np.median(rr[:-1])
    offset = centers - 80 + bounds[:, 1]
    a = offset + 10
    b = offset + np.minimum(200, np.floor(11 * rr / 20).astype(int))
    b[:-1] = np.minimum(b[:-1], centers[1:] - 60)
    keep = (bounds[:, 0] >= 0) & (b < 5000) & (b - a >= 30)
    return keep, a[keep], b[keep]


def _i_phase(signal, baseline, a, b):
    """Linearly sample 12 phases including a and b, then bound signed voltages."""
    step, rest = np.divmod((b - a)[:, None] * np.arange(12), 11)
    left = a[:, None] + step
    right = left + (rest > 0)
    v = (signal.T[left] * ((11 - rest) / 11)[:, :, None]
         + signal.T[right] * (rest / 11)[:, :, None])
    return np.tanh((v - baseline[:, None, :]) / .1)


def _i_qrs(beats, bounds):
    """First peak of maximum absolute voltage inside each half-open QRS."""
    ticks = np.arange(beats.shape[2])
    inside = (ticks >= bounds[:, :1]) & (ticks < bounds[:, 1:])
    peak = np.where(inside[:, None, :], np.abs(beats), -1.).argmax(axis=2)
    v = np.take_along_axis(beats, peak[:, :, None], axis=2)[:, :, 0]
    return np.tanh(v / .3)


def _i_summary(r, q):
    """Keep each QRS peak paired to its own beat and lead before pooling."""
    wave = np.median(r, axis=0).ravel()
    ranked = np.median(np.sort(r, axis=1), axis=0).ravel()
    relative = np.median(q[:, None, :] * r, axis=0).ravel()
    amplitude = np.median(np.abs(q)[:, None, :] * r, axis=0).ravel()
    return wave, ranked, np.concatenate((wave, relative)), np.concatenate((wave, amplitude))


def features(x):
    """Return phase, sorted, signed-QRS and absolute-QRS observations."""
    x = np.asarray(x)
    if x.shape != (12, 5000) or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError("Expected a finite floating (12, 5000) strip")
    x = np.asarray(x, dtype=np.float64, order="C")
    ok, centers = _a_detect(x)
    if centers.size:
        # Smooth once on the full strip so QRS and later phases share a trace.
        signal = _a_smooth(np.where(ok[:, None], x, 0.), 3, axis=1)
        idx = centers[:, None] + np.arange(-80, 81)
        beats = np.ascontiguousarray(signal[:, idx].transpose(1, 0, 2))
        baseline = beats[:, :, 25:41].mean(axis=2)
        beats -= baseline[:, :, None]
        bounds = _a_bounds(beats, ok)
        keep, a, b = _i_windows(centers, bounds)
        if keep.any():
            r = _i_phase(signal, baseline[keep], a, b)
            q = _i_qrs(beats[keep], bounds[keep])
            return _i_summary(r, q)
    return np.zeros(144), np.zeros(144), np.zeros(288), np.zeros(288)
