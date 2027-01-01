"""C. Early QRS negative area, precordial transition and adjacent timing."""

import numpy as np

from policies.candidates.next_a.features import _a_bounds, _a_detect, _a_smooth


_C_LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
_C_LEFT = np.array([6, 7, 8, 9, 10, 1, 5, 0])
_C_RIGHT = np.array([7, 8, 9, 10, 11, 5, 2, 4])
_C_PAIRS = tuple(f"{_C_LEADS[i]}_{_C_LEADS[j]}" for i, j in zip(_C_LEFT, _C_RIGHT))
C_CONTROL_NAMES = ("c.max_lead_median_area_mv_ms",)
C_FULL_NAMES = (
    C_CONTROL_NAMES
    + tuple(f"c.{lead}.{key}" for lead in _C_LEADS
            for key in ("area0_20_mv_ms", "area20_40_mv_ms", "area40_60_mv_ms",
                        "longest_ms", "rate20"))
    + tuple(f"c.{lead}.balance" for lead in _C_LEADS[6:])
    + tuple(f"c.{pair}.{key}" for pair in _C_PAIRS[:5] for key in ("drop", "transition_rate"))
    + tuple(f"c.{pair}.{key}" for pair in _C_PAIRS for key in ("common_mv_ms", "sync_rate12"))
)


def _c_duration(depth):
    """Longest contiguous time below -0.025 mV in each initial deflection."""
    ticks = np.arange(1, depth.shape[2] + 1)
    last_break = np.maximum.accumulate(np.where(depth > .025, 0, ticks), axis=2)
    return 2 * (ticks - last_break).max(axis=2)


def _c_summarize(beats, bounds):
    """Aggregate measurements from baseline-corrected beats with valid bounds."""
    start, end = bounds.T
    idx = start[:, None, None] + np.arange(30)
    first = np.take_along_axis(beats, idx, axis=2)
    # Stop at the first appreciable positive deflection in each lead. This
    # excludes a later S wave while keeping QS complexes up to 60 ms.
    before_r = ~np.logical_or.accumulate(first > .035, axis=2)
    depth = np.where(before_r & (idx < end[:, None, None]), np.maximum(-first, 0.), 0.)
    area = 2 * depth.reshape(len(beats), 12, 3, 10).sum(axis=3)
    # Choose a single lead across the strip. A beatwise maximum would let
    # alternating isolated deflections in different leads mimic persistence.
    control = np.array([np.median(area.sum(axis=2), axis=0).max()])
    duration = _c_duration(depth)
    local = np.column_stack((np.median(area, axis=0), np.median(duration, axis=0),
                             (duration >= 20).mean(axis=0)))

    ticks = np.arange(beats.shape[2])
    inside = (ticks >= start[:, None]) & (ticks < end[:, None])
    chest = np.where(inside[:, None, :], beats[:, 6:], 0.)
    pos, neg = chest.max(axis=2), -chest.min(axis=2)
    balance = (pos - neg) / (.05 + pos + neg)
    active = np.maximum(pos, neg) >= .05
    usable = active[:, :-1] & active[:, 1:]
    left, right = balance[:, :-1], balance[:, 1:]
    drop = np.maximum(left - right, 0.) * usable
    transition = (left < 0.) & (right >= 0.) & usable
    progress = np.column_stack((np.median(drop, axis=0), transition.mean(axis=0)))

    # Intersect in time on the same beat before taking any lead or beat summary.
    common = np.minimum(depth[:, _C_LEFT], depth[:, _C_RIGHT])
    paired = np.column_stack((np.median(2 * common.sum(axis=2), axis=0),
                              (_c_duration(common) >= 12).mean(axis=0)))
    return np.concatenate((control, local.ravel(), np.median(balance, axis=0),
                           progress.ravel(), paired.ravel())), control


def features(x):
    """Return 93 timing and spatial measurements and the one-column C0 control."""
    x = np.asarray(x)
    if x.shape != (12, 5000) or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError("Expected a finite floating (12, 5000) strip")
    x = np.asarray(x, dtype=np.float64, order="C")
    ok, centers = _a_detect(x)
    if centers.size:
        # Use A's 161-sample aligned window and fixed -110 to -80 ms pedestal.
        idx = centers[:, None] + np.arange(-80, 81)
        beats = np.ascontiguousarray(x[:, idx].transpose(1, 0, 2))
        beats[:, ~ok] = 0.
        beats = _a_smooth(beats, 3, axis=2)
        beats -= beats[:, :, 25:41].mean(axis=2, keepdims=True)
        bounds = _a_bounds(beats, ok)
        valid = bounds[:, 0] >= 0
        if valid.any():
            return _c_summarize(beats[valid], bounds[valid])
    return np.zeros(len(C_FULL_NAMES)), np.zeros(len(C_CONTROL_NAMES))
