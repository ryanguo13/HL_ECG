"""A. Separate beatwise voltage and activation timing at 500 Hz.

Values are mV and ms. The named voltage indices are waveform proxies using
the deepest negative excursion in each window, including QS complexes.
"""

import numpy as np
from scipy.ndimage import uniform_filter1d as _a_smooth
from scipy.signal import find_peaks as _a_peaks


_A_LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
_A_LEAD_FIELDS = ("pos_mv", "neg_mv", "central_pos_mv", "central_neg_mv",
                  "peak_delay_ms", "terminal_energy_fraction")
A_NAMES = (
    tuple(f"{lead}.{key}" for lead in _A_LEADS for key in _A_LEAD_FIELDS)
    + tuple(f"{lead}.central_span_fraction" for lead in _A_LEADS[6:])
    + ("onset_ms", "offset_ms", "duration_ms", "peak_spread_ms",
       "cornell_mv", "sokolow_mv", "deepest_plus_v4_mv", "cornell_mv_ms",
       "central_cornell_mv", "central_sokolow_mv")
)
A_FULL_NAMES = tuple(f"a.{stat}.{key}" for stat in ("median", "iqr") for key in A_NAMES)
A_CONTROL_NAMES = tuple(f"a.template.{key}" for key in A_NAMES)
_A_CENTER = 80


def _a_detect(x):
    """Pool clipped 16 ms slope power, excluding the strongest lead at each time."""
    lo, hi = x.min(axis=1), x.max(axis=1)
    ok = (lo >= -8.) & (hi <= 8.)
    ok[ok] = hi[ok] - lo[ok] >= .025
    if not ok.all():
        x = x.copy()
        x[~ok] = 0.
    slope = np.abs(x[:, 8::2] - x[:, :-8:2])
    ref = np.partition(slope, -12, axis=1)[:, -12]
    noise = np.abs(x[:, 1::4] - x[:, ::4]).mean(axis=1)
    ok &= (noise < .06) & (ref > 4 * noise) & (ref > .018)
    if ok.sum() < 2:
        return ok, np.empty(0, dtype=int)
    slope *= (ok / np.maximum(.05, ref))[:, None]
    power = np.minimum(slope, 1.5) ** 2
    pooled = (power.sum(axis=0) - power.max(axis=0)) / (ok.sum() - 1)
    env = _a_smooth(pooled, 11)
    floor = max(0., np.median(env))
    threshold = max(.012, 4 * floor, .1 * np.partition(env, -40)[-40])
    peaks = _a_peaks(env, height=threshold, distance=65, prominence=threshold / 2)[0]
    peaks = peaks[(peaks >= 56) & (peaks < len(env) - 56)]
    # Center on the local slope-energy centroid, not either QRS flank.
    shift = np.arange(-15, 16)
    weights = np.maximum(0., pooled[peaks[:, None] + shift] - floor)
    delta = (weights * shift).sum(axis=1) / np.maximum(weights.sum(axis=1), 1e-12)
    return ok, peaks * 2 + 4 + np.rint(delta * 2).astype(int)


def _a_bounds(beats, ok):
    """Find the active component around the strongest central slope per beat.

    The returned bounds are half-open sample indices in a 161-sample beat.
    A negative start marks an unusable delineation.
    """
    # The centered 12 ms differences span -120 to +120 ms about the anchor.
    speed = beats[:, :, 23:144] - beats[:, :, 17:138]
    gain = np.maximum(.07, np.abs(speed[:, :, 30:91]).max(axis=2))
    power = np.minimum((speed / gain[:, :, None]) ** 2, 2.25)
    env = np.sqrt(np.maximum(0., _a_smooth(power.sum(axis=1) / ok.sum(), 5, axis=1)))
    top = 40 + env[:, 40:81].argmax(axis=1)
    peak = env[np.arange(len(env)), top]
    level = np.maximum(.1 * peak, np.maximum(.025, 2.2 * np.median(env[:, :15], axis=1)))
    bounds = np.full((len(beats), 2), -1, dtype=int)
    for i in np.flatnonzero(peak > level):
        active = np.flatnonzero(env[i] > level[i])
        gaps = np.flatnonzero(np.diff(active) > 10)
        left = gaps[active[gaps] < top[i]]
        right = gaps[active[gaps] >= top[i]]
        # Allow up to 20 ms between deflections. Compensate for smoothing
        # and the slope stencil before converting back to beat coordinates.
        start = (active[left[-1] + 1] if left.size else active[0]) + 22
        end = (active[right[0]] if right.size else active[-1]) + 19
        if 13 <= end - start <= 110 and start <= _A_CENTER < end:
            bounds[i] = start, end
    return bounds


def _a_measure(beats, bounds, ok):
    """Calculate all 88 columns with the same operations on beats and templates."""
    start, end = bounds.T
    ticks = np.arange(beats.shape[2])
    inside = (ticks >= start[:, None]) & (ticks < end[:, None])
    qrs = np.where(inside[:, None, :], beats, 0.)
    pos, neg = qrs.max(axis=2), -qrs.min(axis=2)
    # Neither the central window nor its pedestal depends on delineation.
    core = beats[:, :, _A_CENTER - 15:_A_CENTER + 16]
    cp = np.maximum(0., core.max(axis=2))
    cn = np.maximum(0., -core.min(axis=2))
    delay = 2. * (np.abs(qrs).argmax(axis=2) - start[:, None])
    active = np.maximum(pos, neg) >= .025
    delay[~active] = 0.
    count = np.maximum(1, active.sum(axis=1))
    mean = delay.sum(axis=1) / count
    spread = np.sqrt((((delay - mean[:, None]) ** 2) * active).sum(axis=1) / count)
    energy = qrs ** 2
    terminal = ticks >= end[:, None] - 15
    late = (energy * terminal[:, None, :]).sum(axis=2) / np.maximum(energy.sum(axis=2), 1e-12)
    local = np.stack((pos, neg, cp, cn, delay, late), axis=2)
    span = np.ptp(core[:, 6:], axis=2)
    fractions = span / np.maximum(span.sum(axis=1, keepdims=True), 1e-12)
    duration = 2 * (end - start)
    cornell = (pos[:, 4] + neg[:, 8]) * (ok[4] & ok[8])
    sok_ok = ok[6] & (ok[10] | ok[11])
    summary = np.column_stack((
        2 * (start - _A_CENTER), 2 * (end - _A_CENTER), duration, spread,
        cornell, (neg[:, 6] + pos[:, 10:12].max(axis=1)) * sok_ok,
        (neg.max(axis=1) + neg[:, 9]) * ok[9], cornell * duration,
        (cp[:, 4] + cn[:, 8]) * (ok[4] & ok[8]),
        (cn[:, 6] + cp[:, 10:12].max(axis=1)) * sok_ok,
    ))
    return np.concatenate((local.reshape(len(beats), -1), fractions, summary), axis=1)


def features(x):
    """Return the beat median and IQR (176), and the median waveform control (88)."""
    x = np.asarray(x)
    if x.shape != (12, 5000) or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError("Expected a finite floating (12, 5000) strip")
    x = np.asarray(x, dtype=np.float64, order="C")
    ok, centers = _a_detect(x)
    control = np.zeros(len(A_NAMES))
    if not centers.size:
        return np.zeros(len(A_FULL_NAMES)), control
    idx = centers[:, None] + np.arange(-_A_CENTER, _A_CENTER + 1)
    beats = np.ascontiguousarray(x[:, idx].transpose(1, 0, 2))
    beats[:, ~ok] = 0.
    beats = _a_smooth(beats, 3, axis=2)
    # Fixed local baseline from -110 to -80 ms for both window types.
    beats -= beats[:, :, 25:41].mean(axis=2, keepdims=True)
    bounds = _a_bounds(beats, ok)
    valid = bounds[:, 0] >= 0
    if not valid.any():
        return np.zeros(len(A_FULL_NAMES)), control
    beats, bounds = beats[valid], bounds[valid]
    template = np.median(beats, axis=0, keepdims=True)
    template_bounds = _a_bounds(template, ok)
    if template_bounds[0, 0] >= 0:
        control = _a_measure(template, template_bounds, ok)[0]
    values = _a_measure(beats, bounds, ok)
    lower, median, upper = np.quantile(values, (.25, .5, .75), axis=0)
    return np.concatenate((median, upper - lower)), control
