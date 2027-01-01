"""G. Relative entry and exit of early negative QRS deflections in adjacent leads."""

import numpy as np

from policies.candidates.next_a.features import _a_bounds, _a_detect, _a_smooth
from policies.candidates.next_c.features import _C_LEFT, _C_PAIRS, _C_RIGHT


_G_FIELDS = ("valid_rate", "entry_ms", "entry_pos", "entry_neg", "entry_repeat",
             "exit_ms", "exit_pos", "exit_neg", "exit_repeat")
G_FULL_NAMES = tuple(f"g.{pair}.{key}" for pair in _C_PAIRS for key in _G_FIELDS)
G_PRUNED_INDEX = np.arange(len(G_FULL_NAMES)).reshape(len(_C_PAIRS), -1)[:, :5].ravel()


def _g_intervals(beats, bounds):
    """Return [start, end) relative to QRS onset and the 12 ms validity mask."""
    onset, offset = bounds.T
    idx = onset[:, None, None] + np.arange(30)
    first = np.take_along_axis(beats, idx, axis=2)
    # Use C's first 60 ms, stopping before QRS offset or the first positive R.
    before_r = ~np.logical_or.accumulate(first > .035, axis=2)
    negative = before_r & (idx < offset[:, None, None]) & (first < -.025)
    ticks = np.arange(1, 31)
    run = ticks - np.maximum.accumulate(np.where(negative, 0, ticks), axis=2)
    length = run.max(axis=2)
    # The first maximum ends the earliest longest run. An absent run is [0, 0).
    end = np.where(length > 0, run.argmax(axis=2) + 1, 0)
    return end - length, end, length >= 6


def _g_summary(start, end, valid, shift=0):
    """Summarize right minus left delays. Roll all right beats before pairing."""
    result = np.zeros((len(_C_PAIRS), len(_G_FIELDS)))
    if not len(valid):
        return result.ravel()
    edges = np.stack((start, end), axis=2)
    paired = valid[:, _C_LEFT] & np.roll(valid[:, _C_RIGHT], shift, axis=0)
    lag = np.roll(edges[:, _C_RIGHT], shift, axis=0) - edges[:, _C_LEFT]
    for j in range(len(_C_PAIRS)):
        observed = lag[paired[:, j], j]
        m = len(observed)
        if not m:
            continue
        result[j, 0] = m / len(valid)
        stats = result[j, 1:].reshape(2, 4)
        pos, neg = (observed > 0).sum(axis=0), (observed < 0).sum(axis=0)
        stats[:, 0] = 2. * np.median(observed, axis=0)
        stats[:, 1], stats[:, 2] = pos / m, neg / m
        # Two distinct valid beats must agree on a nonzero direction. Ties
        # remain in the denominator, and one beat cannot show repetition.
        if m > 1:
            stats[:, 3] = (pos * (pos - 1) + neg * (neg - 1)) / (m * (m - 1))
    return result.ravel()


def features(x):
    """Return same-beat and one-beat circular-shift observations (72 each)."""
    x = np.asarray(x)
    if x.shape != (12, 5000) or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError("Expected a finite floating (12, 5000) strip")
    x = np.asarray(x, dtype=np.float64, order="C")
    ok, centers = _a_detect(x)
    if centers.size:
        idx = centers[:, None] + np.arange(-80, 81)
        beats = np.ascontiguousarray(x[:, idx].transpose(1, 0, 2))
        beats[:, ~ok] = 0.
        beats = _a_smooth(beats, 3, axis=2)
        beats -= beats[:, :, 25:41].mean(axis=2, keepdims=True)
        bounds = _a_bounds(beats, ok)
        usable = bounds[:, 0] >= 0
        if usable.any():
            intervals = _g_intervals(beats[usable], bounds[usable])
            return _g_summary(*intervals), _g_summary(*intervals, shift=1)
    return np.zeros(len(G_FULL_NAMES)), np.zeros(len(G_FULL_NAMES))
