"""B. Beatwise repolarization measurements and a matched marginal control."""

import numpy as np
from scipy.ndimage import uniform_filter1d as _b_smooth

from policies.candidates.F3.extension import _f3_anchors, _f3_template


# In F3 order: septal, anterior, lateral, inferior. Keep the same pair
# throughout a run, even if a different pair is stronger on the next beat.
_B_LEFT = np.array([6, 8, 4, 0, 11, 1, 5])
_B_RIGHT = np.array([7, 9, 0, 11, 10, 5, 2])
_B_ZONES = ((0, 1), (1, 2), (2, 5), (5, 7))
_B_MV = np.array([.10, .05, .02, .05])  # dominant QRS, ST, delta ST, T


def _b_measure(x):
    """Return usable beats × leads × measurements, plus a mask on all beats."""
    ok, centers, rr = _f3_anchors(x)
    template = None if centers is None else _f3_template(x, ok, centers)
    if template is None:
        return None
    # Transfer the F3 template offsets (center at sample 140) to each beat.
    # End T before the next activation, using median RR for the last beat.
    _, start, end = template
    cycle = np.diff(centers, append=centers[-1] + round(500 * rr))
    limit = np.minimum(250, np.minimum(84 * cycle // 100, cycle - 20))
    width = end - start
    t_length = limit - width - 45
    valid = t_length >= 20
    if not valid.any():
        return None
    onset = centers[valid] + start - 140
    # Six extra samples support a 13-point centered T average. F3 keeps
    # centers <= 4720 and start <= 164, so the final index is at most 4999.
    beats = x[:, onset[:, None] + np.arange(-19, 256)]
    beats[~ok] = 0.
    beats -= beats[:, :, :14].mean(axis=2, keepdims=True)
    j = 19 + width
    qrs = _b_smooth(beats[:, :, 17:j + 2], 5, axis=2)[:, :, 2:-2]
    dominant = np.take_along_axis(qrs, np.abs(qrs).argmax(axis=2, keepdims=True), axis=2)
    st20 = beats[:, :, j + 7:j + 14].mean(axis=2)
    st60 = beats[:, :, j + 27:j + 34].mean(axis=2)
    tw = _b_smooth(beats[:, :, j + 39:], 13, axis=2)[:, :, 6:-6]
    inside = np.arange(tw.shape[2]) < t_length[valid, None]
    peak = np.where(inside, np.abs(tw), -1.).argmax(axis=2, keepdims=True)
    t = np.take_along_axis(tw, peak, axis=2)
    values = np.stack((dominant[:, :, 0], .5 * (st20 + st60), st60 - st20,
                       t[:, :, 0]), axis=-1)
    return values.swapaxes(0, 1), valid


def _b_pairs(margins, valid, zones):
    """Summarize each event on a single pair per zone, breaking runs at gaps."""
    strength = np.maximum(0., margins)
    hits = strength >= 1.
    count = hits.sum(axis=0)
    mean = (strength / (1. + strength)).mean(axis=0)
    timeline = np.zeros((valid.size, *count.shape), dtype=bool)
    timeline[valid] = hits
    ticks = np.arange(1, valid.size + 1)[:, None, None]
    last_miss = np.maximum.accumulate(np.where(timeline, 0, ticks), axis=0)
    run = (ticks - last_miss).max(axis=0)
    # Lexicographic: number of hits, longest run, mean strength (<1),
    # then earlier pair in F3 order. Never pool hits across changing pairs.
    score = count * (valid.size + 1) + run + mean
    best = np.stack([a + score[a:b].argmax(axis=0) for a, b in zones])
    stats = np.stack((count / len(hits), run, mean), axis=-1)
    return stats[best, np.arange(score.shape[1])]


def _b_summarize(values, valid):
    # Control order: lead, quantity, then median/IQR in mV and +/- hit rates.
    low, mid, high = np.quantile(values, (.25, .5, .75), axis=0)
    unit = values / _B_MV
    control = np.stack((mid, high - low, (unit >= 1.).mean(axis=0),
                        (unit <= -1.).mean(axis=0)), axis=-1).ravel()
    q, st, slope, t = np.moveaxis(unit, -1, 0)
    # Each lead must meet BOTH directional conditions on the SAME beat.
    # For discordance either sign of the dominant QRS is admissible.
    opposite_st = np.maximum(np.minimum(q, -st), np.minimum(-q, st))
    opposite_t = np.maximum(np.minimum(q, -t), np.minimum(-q, t))
    evidence = np.stack((np.minimum(-st, -t), np.minimum(st, t),
                         np.minimum(-st, -slope), np.minimum(st, slope),
                         opposite_st, opposite_t, st, -st), axis=-1)
    paired = np.minimum(evidence[:, _B_LEFT], evidence[:, _B_RIGHT])
    local = _b_pairs(paired[:, :, :6], valid, _B_ZONES)
    # Inferior ST up / high lateral down, then the reverse. The last two
    # pairs are II-aVF and aVF-III, and the third is aVL-I.
    mirror = np.minimum(paired[:, 5:, 6:], paired[:, 2:3, 6:][:, :, ::-1])
    reciprocal = _b_pairs(mirror, valid, ((0, 2),))[:, :, ::2]
    return np.concatenate((control, local.ravel(), reciprocal.ravel())), control


def features(x):
    """Return 268 features and their first 192 marginal-only controls."""
    x = np.asarray(x, dtype=np.float64, order="C")
    if x.shape != (12, 5000):
        raise ValueError("Expected a (12, 5000) strip")
    measured = _b_measure(x)
    if measured is None:
        return np.zeros(268), np.zeros(192)
    return _b_summarize(*measured)
