"""H. Phase-aligned QRS trajectories and swept areas in lead-pair planes."""

import numpy as np

from policies.candidates.next_a.features import _a_bounds, _a_detect, _a_smooth


_H_LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
_H_LEFT, _H_RIGHT = np.triu_indices(12, k=1)
_H_PAIRS = tuple(f"{_H_LEADS[i]}_{_H_LEADS[k]}" for i, k in zip(_H_LEFT, _H_RIGHT))
H_PHASE_NAMES = tuple(f"h.phase{j}.{lead}" for j in range(16) for lead in _H_LEADS)
H_SORT_NAMES = tuple(f"h.rank{j}.{lead}" for j in range(16) for lead in _H_LEADS)
H_LOOP_NAMES = H_PHASE_NAMES + tuple(f"h.signed.{pair}" for pair in _H_PAIRS)
H_ABS_NAMES = H_PHASE_NAMES + tuple(f"h.absolute.{pair}" for pair in _H_PAIRS)


def _h_trajectory(beats, bounds):
    """Sample each valid [start, end) at 16 phases, then normalize across leads."""
    start, end = bounds.T
    # Integer arithmetic keeps both endpoints exact, even for short beats.
    step, rest = np.divmod((end - 1 - start)[:, None] * np.arange(16), 15)
    left = start[:, None] + step
    right = left + (rest > 0)
    rows = np.arange(len(beats))[:, None]
    samples = beats.transpose(0, 2, 1)
    voltage = (samples[rows, left] * ((15 - rest) / 15)[:, :, None]
               + samples[rows, right] * (rest / 15)[:, :, None])
    return voltage / np.sqrt(np.mean(voltage ** 2, axis=2, keepdims=True) + .05 ** 2)


def _h_summary(u):
    """Aggregate beatwise order controls and open-path areas across beats."""
    if not len(u):
        return np.zeros(192), np.zeros(192), np.zeros(258), np.zeros(258)
    phase = np.median(u, axis=0).ravel()
    ranked = np.median(np.sort(u, axis=1), axis=0).ravel()
    # Fifteen steps only. The absolute control retains local reversals that
    # cancel in the signed sum. Both areas are measured before beat pooling.
    left, right = u[:, :, _H_LEFT], u[:, :, _H_RIGHT]
    cross = left[:, :-1] * right[:, 1:] - right[:, :-1] * left[:, 1:]
    signed = np.median(.5 * cross.sum(axis=1), axis=0)
    absolute = np.median(.5 * np.abs(cross).sum(axis=1), axis=0)
    return phase, ranked, np.concatenate((phase, signed)), np.concatenate((phase, absolute))


def features(x):
    """Return phase, independently sorted phase, signed area and absolute area."""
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
            return _h_summary(_h_trajectory(beats[usable], bounds[usable]))
    return _h_summary(np.empty((0, 16, 12)))
