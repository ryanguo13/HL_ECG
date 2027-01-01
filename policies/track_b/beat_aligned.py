"""Track B only. Build 24 binary channels from one 500 Hz strip's landmarks."""

from bisect import bisect_right

import numpy as np

from policies.track_b.mask_features import _LEADS


def _clean(values, low, high):
    if values is None:
        return []
    numbers = (float(x) for x in values if x is not None)
    return sorted({int(x) for x in numbers if np.isfinite(x) and low <= int(x) <= high})


def intervals(qrs_on, qrs_off, t_off):
    """MyCAD beat_aligned at 500 Hz, with half-open intervals in samples."""
    starts = _clean(qrs_on, 0, 4999)
    ends = _clean(qrs_off, 1, 5000)
    tails = _clean(t_off, 1, 5000)

    # The earliest offset strictly before the next onset wins. These
    # windows are disjoint, so each offset can belong to at most one QRS.
    matched = {}
    for start, following in zip(starts, starts[1:] + [5001]):
        i = bisect_right(ends, start)
        if i < len(ends) and ends[i] < following and ends[i] - start <= 120:
            matched[ends[i]] = start

    qrs, stt = [], []
    paired_starts = set(matched.values())
    cursor = 0
    for end in ends:
        if end in matched:
            if matched[end] < cursor:
                continue
            qrs.append((matched[end], end))
        elif end in paired_starts or end < cursor or end >= 5000:
            continue
        # Even if an onset was missed, an offset can begin an ST-T.
        # The cursor excludes overlaps and reuse of the same T offset.
        cursor = end
        i = bisect_right(starts, end)
        limit = min(end + 300, starts[i] if i < len(starts) else 5000)
        j = bisect_right(tails, end + 19)
        if j < len(tails) and tails[j] <= limit:
            cursor = tails[j]
            stt.append((end, cursor))
    return qrs, stt


def render(keypoints):
    """Return QRS I–V6, ST-T I–V6 and the two pre-rasterization counts."""
    mask = np.zeros((24, 5000), dtype=np.uint8)
    counts = [0, 0]
    for i, lead in enumerate(_LEADS):
        for region, runs in enumerate(intervals(*keypoints[lead])):
            counts[region] += len(runs)
            for start, end in runs:
                mask[12 * region + i, start:end] = 1
    return mask, counts
