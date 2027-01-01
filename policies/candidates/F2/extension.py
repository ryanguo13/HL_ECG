"""BeatSync. All time offsets below are samples at 500 Hz, voltages are mV."""

import numpy as np
from scipy.ndimage import uniform_filter1d as _f2_smooth
from scipy.signal import find_peaks as _f2_find_peaks


INCLUDE_OUTLIER = True
F2_LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
F2_RHYTHM = ("failed", "n_peaks_10", "n_valid_10", "bad_lead_fraction", "bpm_75",
             "median_rr_s", "cv", "rmssd_100ms", "pnn50", "rr_entropy",
             "shortest_ratio", "longest_ratio", "qrs_100ms", "qrs_span_rms")
F2_P = np.array([-130, -110, -90, -70, -55])
F2_QRS = np.array([-32, -24, -18, -14, -10, -6, -3, 0, 3, 6, 10, 14, 18, 24, 32, 40])
F2_T = np.array([76, 96, 116, 136, 156, 176, 196, 216])
F2_MORPH = (
    tuple(f"p{i}" for i in range(len(F2_P)))
    + tuple(f"qrs_{2 * t}ms" for t in F2_QRS)
    + ("j", "j20", "j60", "st_slope")
    + tuple(f"t{i}" for i in range(len(F2_T)))
    + ("r", "s", "early_min", "late_max", "area", "abs_area", "net_fraction",
       "p_span", "t_max", "t_min", "t_abs", "t_net_fraction")
)
F2_RESIDUAL = ("early", "center", "late", "rms", "tail_rms", "st", "t")
EXTRA_NAMES = tuple(f"f2.{key}" for key in F2_RHYTHM) + tuple(
    f"f2.{lead}.{key}" for lead in F2_LEADS for key in F2_MORPH
)
if INCLUDE_OUTLIER:
    EXTRA_NAMES += ("f2.outlier.rms", "f2.outlier.relative", "f2.outlier.rr_before",
                    "f2.outlier.rr_after") + tuple(
        f"f2.outlier.{lead}.{key}" for lead in F2_LEADS for key in F2_RESIDUAL
    )


def _f2_detect(x, active):
    """Seek coincident slopes. A transient in one lead cannot create a peak."""
    slope = x[:, 8:] - x[:, :-8]
    power = np.minimum(slope * slope, 0.8 ** 2)
    pooled = (power.sum(axis=0) - power.max(axis=0)) / (active - 1)
    envelope = _f2_smooth(pooled, 29)
    floor = max(0.0, np.median(envelope[::5]))
    # Fourth largest half-second maximum resists a few severe transients.
    ref = np.partition(envelope[:4900].reshape(20, 245).max(axis=1), -4)[-4]
    level = max(0.012 ** 2, 3.5 * floor, floor + 0.085 * (ref - floor))
    peaks = _f2_find_peaks(envelope, distance=125, height=level, prominence=level / 2)[0]
    # With fewer than four isolated complexes the strip-wide reference
    # may collapse to the T wave. Reject weak shoulders locally so that
    # a single tall complex cannot raise the threshold for the whole strip.
    near = np.diff(peaks) <= 210
    strength = envelope[peaks]
    keep = np.ones(len(peaks), dtype=bool)
    keep[1:] &= ~near | (strength[1:] >= 0.025 * strength[:-1])
    keep[:-1] &= ~near | (strength[:-1] >= 0.025 * strength[1:])
    peaks = peaks[keep]
    # A broad complex can have two slope maxima. Center both cases by
    # the local slope-energy centroid before extracting aligned samples.
    offsets = np.arange(-45, 46)
    index = np.clip(peaks[:, None] + offsets, 0, len(pooled) - 1)
    weights = np.maximum(0, pooled[index] - floor)
    delta = (weights * (index - peaks[:, None])).sum(axis=1) / (weights.sum(axis=1) + 1e-12)
    return peaks + 4 + np.rint(delta).astype(int)


def _f2_rr(peaks):
    rr = np.diff(peaks) * 0.002
    typical = np.median(rr)
    change = np.diff(rr)
    # Quantize deviations in 50 ms bins and divide by maximum histogram entropy.
    bins = np.rint((rr - typical) / 0.05).astype(int)
    p = np.unique(bins, return_counts=True)[1] / rr.size
    entropy = -(p * np.log(p)).sum() / np.log(rr.size)
    return (0.8 / typical, typical, rr.std() / rr.mean(), np.sqrt(np.mean(change ** 2)) / 0.1,
            np.mean(np.abs(change) > 0.05 + 1e-12), entropy, rr.min() / typical, rr.max() / typical)


def _f2_morphology(x, peaks, valid):
    """Estimate PR and J from the central beat, then rebase every beat separately."""
    anchors = peaks[valid, None]
    # Keep the QRS clock in physical time. Use the median slope envelope
    # for onset/end proxies. Isolated noise far outside the QRS is excluded.
    local = x[:, anchors + np.arange(-64, 65)]
    median = np.median(local - local[:, :, :15].mean(axis=2, keepdims=True), axis=1)
    velocity = np.sqrt(np.mean(np.square(median[:, 6:] - median[:, :-6]), axis=0))
    speed = _f2_smooth(velocity, 5)
    crossing = np.flatnonzero(speed[12:111] > max(0.01, 0.09 * speed.max())) - 49
    start = min(-10, crossing[0]) if crossing.size else -20
    end = max(10, crossing[-1]) if crossing.size else 20
    baseline = local[:, :, 51 + start:61 + start].mean(axis=2, keepdims=True)
    local -= baseline
    q = np.median(local, axis=1)
    # Use the dominant multilead deflection as a common origin for fine
    # QRS samples, preserving relative delays between leads and beats.
    center = np.argmax(np.sum(q[:, 44:85] ** 2, axis=0)) - 20
    rr = np.diff(peaks)
    typical = np.median(rr)
    before = np.r_[typical, rr][valid]
    after = np.r_[rr, typical][valid]
    # Moderate phase warping only outside the QRS. Avoid sampling a
    # neighboring complex even when an unusually short interval occurs.
    p_scale = np.minimum(np.clip(np.sqrt(before / 400), 0.75, 1.15), 0.75 * before / 130)
    t_scale = np.minimum(np.clip(np.sqrt(after / 400), 0.7, 1.15), 0.78 * after / 216)
    p = x[:, anchors + np.rint(p_scale[:, None] * F2_P).astype(int)] - baseline
    t = x[:, anchors + np.rint(t_scale[:, None] * F2_T).astype(int)] - baseline
    st = x[:, anchors + end + np.array([0, 10, 30])] - baseline
    mp = np.median(p, axis=1)
    mt = np.median(t, axis=1)
    ms = np.median(st, axis=1)
    core = q[:, 64 + start:65 + end]
    span = core.max(axis=1) - core.min(axis=1)
    area = core.mean(axis=1)
    magnitude = np.abs(core).mean(axis=1)
    # Nonlinear summaries retain polarity, low-amplitude waves and shape
    # information beyond what linear combinations of phase samples can see.
    summary = np.column_stack((
        core.max(axis=1), core.min(axis=1),
        core[:, :max(1, core.shape[1] // 3)].min(axis=1) / 0.4,
        core[:, core.shape[1] * 2 // 3:].max(axis=1) / 0.4,
        area / 0.25, magnitude / 0.25, area / (magnitude + 0.02),
        np.ptp(mp, axis=1) / 0.15, mt.max(axis=1) / 0.3, mt.min(axis=1) / 0.3,
        np.abs(mt).mean(axis=1) / 0.15, mt.mean(axis=1) / (np.abs(mt).mean(axis=1) + 0.02),
    ))
    shape = np.column_stack((mp / 0.15, q[:, 64 + center + F2_QRS] / 0.6, ms / 0.15,
                             (ms[:, 2] - ms[:, 0]) / 0.15, mt / 0.3, summary))
    result = [np.array([(end - start) / 50, np.sqrt(np.mean(span ** 2))]), shape.ravel()]
    if INCLUDE_OUTLIER:
        residual = local[:, :, 14:115] - q[:, None, 14:115]
        energy = np.mean(residual ** 2, axis=2)
        # Pick one and the same beat in every lead. Trim the strongest
        # lead from the rank statistic to reject single-channel glitches.
        score = np.sqrt(np.maximum(0, energy.sum(axis=0) - energy.max(axis=0)) / 11)
        k = score.argmax()
        d = residual[:, k]
        details = np.column_stack((
            d[:, :35].mean(axis=1), d[:, 35:66].mean(axis=1), d[:, 66:].mean(axis=1),
            np.sqrt(energy[:, k]), np.sqrt(np.mean(d[:, 66:] ** 2, axis=1)),
            (st[:, k] - ms).mean(axis=1), (t[:, k] - mt).mean(axis=1),
        ))
        # Limit the influence of an isolated bad channel on the selected beat.
        limit = 0.03 + 3 * score[k]
        details = np.clip(details, -limit, limit)
        result.extend((np.array([score[k] / 0.15, score[k] / (magnitude.mean() + 0.02),
                                 before[k] / typical, after[k] / typical]), details.ravel() / 0.25))
    return np.concatenate(result)


def extra_features(x: np.ndarray) -> np.ndarray:
    """Return a fixed-width beat representation or an explicit failure row."""
    x = np.asarray(x)
    if x.shape != (12, 5000) or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError("Expected a finite floating (12, 5000) ECG")
    x = np.asarray(x, dtype=np.float64, order="C")
    lo, hi = x.min(axis=1), x.max(axis=1)
    ok = (lo >= -8) & (hi <= 8)
    x = np.where(ok[:, None], x, 0)
    noise = np.mean((x[:, 1::4] - x[:, ::4]) ** 2, axis=1)
    ok &= (np.ptp(x, axis=1) >= 0.025) & (noise < 0.12 ** 2)
    x[~ok] = 0
    active = np.count_nonzero(ok)
    z = np.zeros(len(EXTRA_NAMES), dtype=np.float64)
    z[0], z[3] = 1, 1 - active / 12
    if active < 3:
        return z
    smooth = _f2_smooth(x, 9, axis=1)
    peaks = _f2_detect(smooth, active)
    valid = (peaks >= 150) & (peaks < 4750)
    z[1:3] = len(peaks) / 10, np.count_nonzero(valid) / 10
    if np.count_nonzero(valid) < 3:
        return z
    z[0] = 0
    z[4:12] = _f2_rr(peaks)
    z[12:] = _f2_morphology(smooth, peaks, valid)
    return np.clip(z, -8, 8)
