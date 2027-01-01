"""D. Repeated QRS width and terminal activation patterns in one strip."""

import numpy as np

from policies.candidates.next_a.features import _a_detect, _a_bounds, _a_smooth


# Septal, anterior, lateral, inferior in F3 order. Use the same 161-sample
# beats and local baseline as A for both individual beats and the template.
_D_ZONES = ((6, 7), (8, 9), (4, 0, 11, 10), (1, 5, 2))
_D_SCALE = np.array([2., 3., 3., 3., 3.])  # 48 times (1/24, 1/16, ...)


def _d_median_ms(terminal):
    """Exclude negative sentinels. Each input row has at least one valid lead."""
    ordered = np.sort(terminal, axis=1)
    middle = ordered.shape[1] + (ordered < 0).sum(axis=1)
    rows = np.arange(len(ordered))
    # The factor of two from samples to ms cancels the central-pair average.
    return ordered[rows, (middle - 1) // 2] + ordered[rows, middle // 2]


def _d_measure(beats, bounds):
    """Width, four relative terminal times and their range in ms."""
    start, end = bounds.T
    ticks = np.arange(3, beats.shape[2] - 3)
    inside = (ticks >= start[:, None]) & (ticks < end[:, None])
    slope = np.abs(beats[:, :, 6:] - beats[:, :, :-6])
    slope *= inside[:, None, :]
    threshold = np.maximum(.025, .2 * slope.max(axis=2, keepdims=True))
    terminal = np.where(slope >= threshold, ticks, -1).max(axis=2)
    valid = (start >= 0) & np.logical_and.reduce(
        [(terminal[:, leads] >= 0).any(axis=1) for leads in _D_ZONES])
    out = np.zeros((len(beats), 6))
    if valid.any():
        times = terminal[valid]
        reference = _d_median_ms(times)
        regional = np.column_stack([_d_median_ms(times[:, leads]) for leads in _D_ZONES])
        out[valid, 0] = 2. * (end[valid] - start[valid])
        out[valid, 1:5] = regional - reference[:, None]
        out[valid, 5] = np.ptp(regional, axis=1)
    return out, valid


def _d_mode(coords):
    """Return the densest radius-0.5 neighborhood, independent of beat order."""
    # Keep distances in units of 1/48 to make boundary comparisons exact.
    dist = np.abs(coords[:, None] - coords[None, :]).max(axis=2)
    near = dist <= 24.
    count = near.sum(axis=1)
    total = (dist * near).sum(axis=1)
    best = min(range(len(coords)), key=lambda i: (-count[i], total[i], *coords[i]))
    return near[best]


def _d_groups(values, valid):
    """Contrast two repeated modes, preserving gaps in the original timeline."""
    out = np.zeros(12)
    out[8] = 1.  # no repeated pair of modes
    usable = np.flatnonzero(valid)
    if usable.size < 4:
        return out
    coords = values[usable, :5] * _D_SCALE
    main = _d_mode(coords)
    if main.sum() < 2:
        return out
    primary = np.median(values[usable[main]], axis=0)
    center = primary[:5] * _D_SCALE
    far = ~main & (np.abs(coords - center).max(axis=1) >= 48.)
    if far.sum() < 2:
        return out
    second = _d_mode(coords[far])
    if second.sum() < 2:
        return out
    other = usable[far][second]
    difference = np.median(values[other], axis=0) - primary
    if np.max(np.abs(difference[:5] * _D_SCALE)) < 48.:
        return out
    out[:6] = difference
    out[6:9] = main.sum() / usable.size, len(other) / usable.size, 0.

    # Rejected and unassigned beats break runs and cannot cause a transition.
    labels = np.zeros(len(valid), dtype=int)
    labels[usable[main]] = 1
    labels[other] = 2
    ticks = np.arange(1, len(labels) + 1)[:, None]
    active = labels[:, None] == (1, 2)
    last_gap = np.maximum.accumulate(np.where(active, 0, ticks), axis=0)
    out[9:11] = (ticks - last_gap).max(axis=0)
    out[11] = np.count_nonzero(labels[1:] * labels[:-1] == 2) / (len(labels) - 1)
    return out


def features(x):
    """Return full (19), template only (7), and no-continuity (16) vectors."""
    x = np.asarray(x)
    if x.shape != (12, 5000) or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError("Expected a finite floating (12, 5000) strip")
    x = np.asarray(x, dtype=np.float64, order="C")
    ok, centers = _a_detect(x)
    full = np.zeros(19)
    full[6] = full[15] = 1.  # missing template, missing pair of modes
    if centers.size:
        idx = centers[:, None] + np.arange(-80, 81)
        beats = np.ascontiguousarray(x[:, idx].transpose(1, 0, 2))
        beats[:, ~ok] = 0.
        beats = _a_smooth(beats, 3, axis=2)
        beats -= beats[:, :, 25:41].mean(axis=2, keepdims=True)
        values, valid = _d_measure(beats, _a_bounds(beats, ok))
        if valid.any():
            template = np.median(beats[valid], axis=0, keepdims=True)
            row, present = _d_measure(template, _a_bounds(template, ok))
            full[:6] = row[0]
            full[6] = not present[0]
            full[7:] = _d_groups(values, valid)
    return full, full[:7].copy(), full[:16].copy()
