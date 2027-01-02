"""Replay the registered AP predictions and inspect their voltage paths on grouped fit.

Only scalar diagnostics and summaries of existing waveforms. Neither new policy
observations nor scores are fitted, cached or returned to a classifier.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from policies.candidates.next_al.features import _al_interpolate, _al_offsets
from policies.candidates.next_ao.features import _ao_predict
from policies.candidates.next_ap.features import _ap_channels
from . import allocation, allocation_design, allocation_fit, innovation, observe
from .ak_beats import _windows
from .ao_wave import _cos
from .c_cube import publish
from .split import FOLDS


def _path(d):
    """Net, range, total variation and movement beyond the shortest visit to both extremes."""
    walk = np.cumsum(d, axis=0)
    span = np.maximum(walk.max(0), 0.) - np.minimum(walk.min(0), 0.)
    net = walk[-1]
    total = abs(d).sum(0)
    extra = total - 2.*span + abs(net)
    if np.any(extra < -1e-10*np.maximum(total, 1.)):
        raise ValueError("Inconsistent path extent")
    return net, span, total, np.maximum(extra, 0.)


def _turns(d):
    """Height retraced immediately at each interior voltage sample. Ignore zeros."""
    a, b = d[:-1], d[1:]
    return np.where(a*b < 0., np.minimum(abs(a), abs(b)), 0.)


def _common(turn):
    """Probability two distinct leads turn together, above a uniform phase reference.

    Weight each time by retraced height. The denominator comprises cross-lead
    pairs only, with arbitrary timestamps. Cyclically shifting one lead by all
    possible offsets would give the reference probability 1 / n.
    """
    i, j = np.triu_indices(turn.shape[1], k=1)
    energy = turn.sum(0)
    denom = energy[i] @ energy[j]
    return float((turn[:, i]*turn[:, j]).sum()/denom - 1./len(turn)) if denom > 1e-24 else 0.


def _repeat(a, b):
    """Independent halves. Remove each lead's temporal mean before comparing turns."""
    ta, tb = (_turns(v) for v in (a, b))
    ta -= ta.mean(0)
    tb -= tb.mean(0)
    da, db = (t-t.mean(1, keepdims=True) for t in (ta, tb))
    return (_cos(a, b), _cos(ta, tb), _cos(ta, np.roll(tb, len(tb)//2, axis=0)),
            _cos(ta.sum(1), tb.sum(1)), _cos(da, db))


def _trajectory(d, voltage):
    net, span, total, extra = _path(d)
    denom = max(total.sum(), 1e-12)
    walk = np.vstack((np.zeros_like(net), np.cumsum(d, axis=0)))
    turns = _turns(d)
    # The voltage reference is the median of actual registered waveforms,
    # independent of how we form the three difference sequences.
    v = voltage[-1]-voltage[0]
    return (np.maximum(d, 0.).sum()/6, -np.minimum(d, 0.).sum()/6,
            span.mean(), abs(net).sum()/denom, extra.sum()/denom,
            turns.sum()/denom, _common(turns), _cos(v, net),
            _cos(walk-walk.mean(0), voltage-voltage.mean(0)),
            abs(v[net*v < 0.]).sum()/max(abs(v).sum(), 1e-12))


def _halves(x):
    """Re-estimate the AL clock and AO leave-one-beat systems inside each half."""
    z = _al_interpolate(x, _al_offsets(x))
    p = _ao_predict(z)[1]
    return np.median(np.diff(z[:, :, 6:], axis=1), 0), np.median(p, 0)


BASE = ("positive", "negative", "span", "net_fraction", "extra_fraction", "turn_fraction",
        "coincident", "end_cos", "voltage_cos", "wrong_sign_mass")
SPLIT = ("steps", "turns", "shift_turns", "common", "lead_specific")
FIELDS = (*(f"{k}_{s}" for k in ("Y", "P", "U") for s in BASE),
          "voltage_peak", "voltage_rms", "voltage_span", "pred_peak", "saturation", "saturated_mass",
          "saturated_up", "saturated_down", "net_reversed", "sign_mass_reversed", "Y_P_cos",
          "edge_mass", "interior_extra", "interior_common", "unaligned_extra", "unaligned_common",
          "beat_extra", "beat_common", "boundary_sd", "clipped", "noise", "drift", "offset", "beats")
REPEAT = tuple(f"{k}_{s}" for k in ("Y", "P", "U") for s in SPLIT)


def _segment(x, scale, span, stats):
    offsets = _al_offsets(x)
    z = _al_interpolate(x, offsets)
    measured = np.diff(z[:, :, 6:], axis=1)
    _, prediction, error, _, _ = _ao_predict(z)
    if not np.allclose(measured, prediction+error, rtol=0., atol=2e-12):
        raise ValueError("Chest differences are not recovered by AO")
    y, p = (np.median(v, 0) for v in (measured, prediction))
    v = np.median(z[:, :, 6:], 0)
    u = np.tanh(p/scale)
    rows = _ap_channels(p, scale)[0].reshape(3, -1)
    codes = rows/np.sqrt(2.*(np.linalg.norm(rows[0])**2+1.))
    # Scale U back to mV in the small-signal limit. Do not apply AP's joint
    # normalization, which would confound the compression comparison.
    net = p.sum(0)
    reverse = net*u.sum(0) < 0.
    sat = abs(u) >= .95
    denom = max(abs(p).sum(), 1e-12)
    interior = p[1:-1]
    pre = np.median(_ao_predict(x)[1], 0)
    beat_extra = []
    beat_common = []
    for d in prediction:
        beat_extra.append(_path(d)[3].sum()/max(abs(d).sum(), 1e-12))
        beat_common.append(_common(_turns(d)))
    metrics = np.r_[*[_trajectory(d, v) for d in (y, p, scale*u)],
                    np.max(abs(v), 0).mean(), np.sqrt(np.mean(v*v)), np.ptp(v, axis=0).mean(),
                    abs(p).max(0).mean(), sat.mean(), abs(p[sat]).sum()/denom,
                    np.mean(u >= .95), np.mean(u <= -.95), reverse.mean(),
                    abs(net[reverse]).sum()/max(abs(net).sum(), 1e-12), _cos(y, p),
                    abs(p[[0, -1]]).sum()/denom,
                    _path(interior)[3].sum()/max(abs(interior).sum(), 1e-12), _common(_turns(interior)),
                    _path(pre)[3].sum()/max(abs(pre).sum(), 1e-12), _common(_turns(pre)),
                    np.median(beat_extra), np.median(beat_common), span.std(0).mean(),
                    np.mean(abs(offsets) == 1.), stats["noise"], stats["drift"], stats["offset"], len(x)]
    repeat = np.zeros(len(REPEAT))
    if len(x) >= 10:
        (ya, pa), (yb, pb) = (_halves(x[j::2]) for j in (0, 1))
        repeat[:] = np.r_[_repeat(ya, yb), _repeat(pa, pb), _repeat(np.tanh(pa/scale), np.tanh(pb/scale))]
    # Matching uses only whole-strip amplitudes and peaks, never a turn measure.
    amplitude = np.r_[abs(p).sum(0), np.max(abs(v), 0)]
    return codes, metrics, repeat, amplitude, np.stack((y, p))


def _part(ids):
    waves = observe.raw_data()
    n = len(ids)
    numbers = np.empty(n, dtype=int)
    metrics = np.zeros((n, 2, len(FIELDS)))
    repeat = np.zeros((n, 2, len(REPEAT)))
    amplitude = np.zeros((n, 2, 12))
    signals = np.zeros((n, 2, 26, 6))
    codes = np.zeros((n, 3, 336))
    with threadpool_limits(1):
        for i, key in enumerate(ids):
            q, r, span, stats = _windows(waves[key])
            numbers[i] = len(q)
            if len(q) < 5:
                continue
            for j, (x, scale, section) in enumerate(((q, .05, slice(0, 192)), (r, .02, slice(192, 336)))):
                part = _segment(x, scale, span[:, 2*j:2*j+2], stats)
                signal = slice(15) if j == 0 else slice(15, None)
                codes[i, :, section], metrics[i, j], repeat[i, j], amplitude[i, j], signals[i, :, signal] = part
    return ids, codes, numbers, metrics, repeat, amplitude, signals


def _describe(rows):
    if not len(rows):
        return dict(n=0)
    return dict(n=len(rows), median=np.median(rows, 0).tolist(), mean=rows.mean(0).tolist())


def _replay(fold):
    checks = np.empty((len(fold), 3, 2, len(allocation_design.STATS)))
    valid, refs = allocation_design._read(fold, codes=True, diagnostics=checks)
    beats = np.empty(len(fold), int)
    rows = np.empty((len(fold), 2, len(FIELDS)))
    repeat = np.empty((len(fold), 2, len(REPEAT)))
    amplitude = np.empty((len(fold), 2, 12))
    signals = np.empty((len(fold), 2, 26, 6))
    seen = np.zeros(len(fold), bool)
    error = 0.
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = np.array_split(np.arange(len(fold)), 100)
        for ids, codes, n, metrics, rep, amp, sig in pool.map(_part, jobs):
            if seen[ids].any() or not np.isfinite(codes).all():
                raise ValueError("Invalid AP replay")
            seen[ids] = True
            beats[ids], rows[ids], repeat[ids], amplitude[ids] = n, metrics, rep, amp
            signals[ids] = sig
            for j, k in enumerate(("AP", "APabs", "APsort")):
                error = max(error, float(np.max(abs(codes[:, j]-refs[k][ids, 336:]))))
    if (not seen.all() or error >= 2e-10 or not np.array_equal(beats, checks[:, 0, 0, 0])
            or not np.array_equal(valid, beats > 0)
            or not all(np.isfinite(a).all() for a in (rows, repeat, amplitude, signals))):
        raise ValueError("AP support or waveform drift")
    return beats, rows, repeat, amplitude, signals, refs["AP"], error


def audit():
    from .ap_wave_pairs import matched

    locked = {**innovation.locked(), **allocation.locked()}
    y, fold, h = allocation_fit._inputs()
    observe.verify_raw()
    beats, rows, repeat, amp, sig, ap, error = _replay(fold)
    good, many = beats >= 5, beats >= 10
    print("AP replay", error, int(good.sum()), int(many.sum()), flush=True)
    return dict(fields=FIELDS, repeat_fields=REPEAT, max_abs_error=error,
                unsupported=int((beats == 0).sum()), short=int(((beats > 0) & ~good).sum()),
                supported=_describe(rows[good]), five_to_nine=_describe(rows[good & ~many]),
                ten_plus=_describe(rows[many]), independent_halves=_describe(repeat[many]),
                matches=matched(locked, y, fold, beats, rows, repeat, amp, sig, ap, h))


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("ap_wave", audit())
