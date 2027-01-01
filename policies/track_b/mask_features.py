"""Track B1 only. One 10 s, 500 Hz binary strip, QRS I–V6 then ST-T I–V6.

Runs are half-open. Edge-touching runs are censored because the mask does
not distinguish a complete interval at the boundary from a truncated one.
RR is a proxy from majority QRS centers. No R-peak position is encoded.
"""

import numpy as np


_LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
_I, _J = np.triu_indices(12, k=1)
_STATS = ("mean", "median", "sd", "range", "mean_abs_step")
_CHANNEL = (
    "missing", "edge_fraction", "bad_width_fraction", "overlap_fraction", "valid_per_10",
    "valid_duty", *("width_100ms." + k for k in _STATS),
    "consensus_hit", "start_lag_50ms", "end_lag_50ms",
)
_REGION = (
    "active_fraction", "consensus_per_10", "consensus_width_100ms",
    *(f"{lead}.{key}" for lead in _LEADS for key in _CHANNEL),
    *(f"dice.{_LEADS[i]}.{_LEADS[j]}" for i, j in zip(_I, _J)),
)
_RR = ("missing", "single_interval", *("seconds." + k for k in _STATS),
       "cv", "rmssd_s", "pnn50", "below_240ms_fraction")
_QT = ("qrs_paired_fraction", "stt_paired_fraction", "mean_400ms", "sd_400ms")
FEATURE_NAMES = (
    tuple(f"b1.{region}.{k}" for region in ("qrs", "stt") for k in _REGION)
    + tuple(f"b1.rr_proxy.{k}" for k in _RR)
    + tuple(f"b1.qt.{lead}.{k}" for lead in _LEADS for k in _QT)
)


def _runs(mask):
    change = np.diff(mask.astype(np.int8), axis=1, prepend=np.int8(0), append=np.int8(0))
    lead, start = np.nonzero(change > 0)
    return lead, start, np.nonzero(change < 0)[1]


def _stats(values):
    if not values.size:
        return (0.,) * len(_STATS)
    step = np.abs(np.diff(values)).mean() if values.size > 1 else 0.
    return values.mean(), np.median(values), values.std(), np.ptp(values), step


def _counts(lead):
    return np.bincount(lead, minlength=12)


def _region(mask, overlap, lo, hi):
    lead, start, end = _runs(mask)
    edge = (start == 0) | (end == 5000)
    bad = (end - start < lo) | (end - start > hi)
    clash = overlap[lead, end] != overlap[lead, start]
    total = np.maximum(1, _counts(lead))
    flags = [_counts(lead[flag]) / total for flag in (edge, bad, clash)]
    good = ~(edge | bad | clash)
    lead, start, end = lead[good], start[good], end[good]
    count = _counts(lead)
    active = np.count_nonzero(count)

    # Label valid intervals from one. Zero is background. Matching the run
    # containing each consensus center avoids a one-beat shift after a miss.
    ids = np.zeros(mask.shape, dtype=np.int32)
    ids[lead, start] = np.arange(1, len(lead) + 1)
    ids[lead, end] = -ids[lead, start]
    np.cumsum(ids, axis=1, out=ids)
    valid = ids > 0
    _, left, right = _runs((valid.sum(axis=0) > active // 2)[None, :])
    match = ids[:, (left + right) // 2]
    hit = match > 0
    hits = hit.sum(axis=1)
    lags = [((bounds[match - 1] - ref) * hit).sum(axis=1) / (25 * np.maximum(hits, 1))
            for bounds, ref in ((start, left), (end, right))]
    widths = (end - start) / 50
    stats = np.array([_stats(widths[lead == i]) for i in range(12)])
    channels = np.column_stack((count == 0, *flags, count / 10, valid.mean(axis=1),
                                stats, hits / max(1, left.size), *lags))

    z = valid.astype(np.float64)
    gram = z @ z.T
    size = gram.diagonal()
    dice = 2 * gram[_I, _J] / np.maximum(1, size[_I] + size[_J])
    summary = [active / 12, len(left) / 10, (right - left).mean() / 50 if left.size else 0.]
    # At 500 Hz the sum of the two sample boundaries is the center in ms.
    return np.concatenate((summary, channels.ravel(), dice)), left + right, (lead, start, end)


def _rhythm(centers_ms):
    rr = np.diff(centers_ms)
    step = np.diff(rr)
    return np.array([
        rr.size == 0, rr.size == 1, *_stats(rr / 1000),
        rr.std() / rr.mean() if rr.size else 0.,
        np.sqrt(np.mean((step / 1000) ** 2)) if step.size else 0.,
        (np.abs(step) > 50).mean() if step.size else 0.,
        (rr < 240).mean() if rr.size else 0.,
    ])


def _paired(qrs, stt):
    # ST-T may survive a missed QRS. Only join exactly adjacent runs in
    # the same lead, with no extrapolation across gaps or masked edges.
    q, a, b = qrs
    t, c, d = stt
    _, i, j = np.intersect1d(q * 5000 + b, t * 5000 + c, assume_unique=True, return_indices=True)
    lead = q[i]
    qt = (d[j] - a[i]) / 200
    n = _counts(lead)
    mean = np.bincount(lead, weights=qt, minlength=12) / np.maximum(n, 1)
    var = np.bincount(lead, weights=(qt - mean[lead]) ** 2, minlength=12) / np.maximum(n, 1)
    return np.column_stack((n / np.maximum(_counts(q), 1), n / np.maximum(_counts(t), 1),
                            mean, np.sqrt(var))).ravel()


def features(x):
    """Return a finite float64 vector in FEATURE_NAMES order, without any fit state."""
    x = np.asarray(x)
    if x.shape != (24, 5000) or x.dtype.kind not in "buif" or not ((x == 0) | (x == 1)).all():
        raise ValueError("Expected one binary (24, 5000) interval mask")
    mask = x.astype(bool, copy=False)
    overlap = np.zeros((12, 5001), dtype=np.int32)
    np.cumsum(mask[:12] & mask[12:], axis=1, out=overlap[:, 1:])
    # beat_aligned permits QRS up to 240 ms and ST-T between 40 and 600 ms.
    q, centers, qrs = _region(mask[:12], overlap, 1, 120)
    t, _, stt = _region(mask[12:], overlap, 20, 300)
    return np.concatenate((q, t, _rhythm(centers), _paired(qrs, stt)))
