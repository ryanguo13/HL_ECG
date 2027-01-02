"""Grouped-fit replay of the three registered AQ voltage paths. No scoring or training."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from policies.candidates.next_al.features import _al_interpolate, _al_offsets
from policies.candidates.next_ao.features import _ao_predict
from . import observe, passage, passage_design, passage_fit
from .ak_beats import _windows
from .ao_wave import _cos
from .c_cube import publish
from .split import FOLDS


ARMS = ("AQ", "AQflat", "AQshift")
BLOCKS = ("Q", "R")
TOL = 2.e-10
WEAK = .005  # mV, the floor in AO. Only used in this audit.


def _ratio(x, y):
    return np.divide(x, y, out=np.zeros_like(x, dtype=float), where=y > 0.)


def _bands(p):
    """Count crossings by parity. Odd bands lie between the initial and final levels.

    Their net width is divided equally among steps moving toward the final level.
    Even bands have no net movement. Multiplicities refer to positive-width bands.
    """
    x = np.vstack((np.zeros(p.shape[1]), p.cumsum(0)))
    levels = np.sort(x, axis=0)
    width = np.diff(levels, axis=0)
    # A level immediately above the lower edge is crossed iff successive
    # vertices lie on opposite sides. This avoids midpoints rounding to endpoints.
    above = x[:, None] > levels[None, :-1]
    crossing = (above[:-1] != above[1:]) & (width > 0.)
    count = crossing.sum(0)
    odd = count % 2 == 1
    same = np.sign(p) == np.sign(x[-1])
    chosen = crossing & odd & same[:, None]
    if not np.array_equal(chosen.sum(0), odd * (count//2+1)):
        raise ValueError("AQ level parity or direction mismatch")
    shared = chosen * (width/(count//2+1))
    a = shared.sum(1)
    length = abs(p)
    total = length.sum(0)
    end = abs(x[-1])
    errors = [np.max(abs((crossing*width).sum(1)-length)),
              np.max(abs(a.sum(0)-end)), np.max(abs((np.sign(p)*a).sum(0)-x[-1]))]
    if max(errors) >= TOL or np.any(a > length+TOL):
        raise ValueError("AQ step length or net displacement drift")
    f = np.clip(_ratio(a, length), 0., 1.)
    g = np.clip(_ratio(end, total), 0., 1.)
    return f, g, width, count, a, (shared*(count >= 3)).sum(1), max(errors)


def _angles(p, scale):
    f, g, width, count, a, shared, error = _bands(p)
    rms = np.sqrt((p*p).mean(0))
    u = np.tanh(np.vstack((p, rms))/scale)
    if np.linalg.norm(p) <= 1.e-10:
        u.fill(0.)
    u /= np.sqrt(2.*(1.+np.sum(u*u)))
    angles = np.stack((f, np.broadcast_to(g, f.shape), np.roll(f, len(f)//2, axis=0)))
    angles = np.concatenate((angles, np.broadcast_to(g, (3, 1, 6))), axis=1)*(np.pi/2.)
    codes = np.stack((u*np.cos(angles), u*np.sin(angles)), axis=2)
    delta = ((codes[1:]-codes[0])**2).sum(2)
    chord = 4.*u*u*np.sin(.5*(angles[1:]-angles[0]))**2
    if (np.max(abs(delta-chord)) >= TOL or np.max(abs((codes**2).sum(2)-u*u)) >= TOL
            or np.any(delta[:, -1])):
        raise ValueError("AQ angle, energy or last row mismatch")
    return codes, angles, u, width, count, a, shared, error


def _prediction(x):
    return np.median(_ao_predict(x)[1], 0)


def _half(x, scale):
    """Independent AL clock and leave-one-beat equations inside each subset."""
    p = _prediction(_al_interpolate(x, _al_offsets(x)))
    c, angles, u = _angles(p, scale)[:3]
    f = angles[0, :-1]
    return p, c, u, f, angles[0, -1]


REPEAT = ("P", "U", "AQ", "return_time", "net_time", "return_last", "net_last",
          "flat_delta", "shift_delta", "local", "wrong_phase", "angle_deg", "g_deg",
          "weighted_angle_deg", "net_time_nonzero", "local_nonzero")


def _repeat(a, b):
    (p, c, u, f, g), (q, d, v, h, k) = a, b
    power = .5*(u[:-1]**2+v[:-1]**2)
    # A signed local angle relative to g, independent of U's sign. The wrong
    # phase control moves only the angle and retains the target magnitudes.
    left, right = f-g, h-k
    focus = abs(u[:-1])*left
    other = abs(v[:-1])*right
    nonzero = lambda x, y: float(min(np.linalg.norm(x), np.linalg.norm(y)) > 1.e-12)
    return np.array([_cos(p, q), _cos(u[:-1], v[:-1]), _cos(c[0], d[0]),
                     *(_cos(c[0, r, j], d[0, r, j]) for r in (slice(None, -1), -1) for j in (0, 1)),
                     *(_cos(c[0]-c[j], d[0]-d[j]) for j in (1, 2)),
                     _cos(focus, other), _cos(focus, abs(v[:-1])*np.roll(right, len(h)//2, axis=0)),
                     np.degrees(abs(f-h)).mean(), np.degrees(abs(g-k)).mean(),
                     _ratio((power*np.degrees(abs(f-h))).sum(), power.sum()),
                     nonzero(c[0, :-1, 1], d[0, :-1, 1]), nonzero(focus, other)])


FIELDS = ("beats", "noise", "drift", "boundary_sd_ms", "clock_rms", "clock_limit",
          "sample_clipped", "total_mV", "net_mV", "return_mV", "net_fraction",
          "g_mean", "f_mean", "f_zero", "f_one", "weak_cells", "weak_power", "edge_power",
          "single_mV", "twice_mV", "three_plus_mV", "shared_net_mV", "multi_net_fraction",
          "odd_multi_leads", "trim_g_deg", "trim_f_deg", "unaligned_g_deg", "unaligned_f_deg",
          "trimmed_net_fraction", "unaligned_net_fraction",
          *(f"{name}_{col}" for name in ARMS
            for col in ("time_return", "time_net", "last_return", "last_net")),
          *(f"{name}_{col}" for name in ARMS[1:] for col in
            ("deg", "weighted_deg", "over45_power", "delta2", "return2", "net2",
             "weak2", "edge2", "multiple2", "donor_weak2", "donor_edge2")))


def _segment(x, scale, span, stats):
    offset = _al_offsets(x)
    aligned = _al_interpolate(x, offset)
    p = _prediction(aligned)
    code, angle, u, width, count, a, shared, error = _angles(p, scale)
    f, g = angle[0, :-1], angle[0, -1]
    power = u[:-1]**2
    weak = abs(p) < WEAK
    edge = np.zeros_like(weak)
    edge[[0, -1]] = True
    total, net = abs(p).sum(), a.sum()
    travel = count*width
    pre = _prediction(x)
    f0, g0 = _bands(pre)[:2]
    fi, gi = _bands(p[1:-1])[:2]
    # Clipping phase coordinates and limiting the two clock parameters are
    # distinct. Only the first and last sample can fall outside the phase grid.
    clip = np.column_stack((offset[:, 0] > 0., offset[:, 1] < 0.))
    values = [len(x), stats["noise"], stats["drift"], span.std(0).mean(),
              np.sqrt((offset**2).mean()), (abs(offset) == 1.).mean(), clip.mean(),
              total, net, total-net, _ratio(net, total), np.degrees(g).mean()/90.,
              np.degrees(f).mean()/90., (f <= 1.e-10).mean(), (f >= np.pi/2.-1.e-10).mean(),
              weak.mean(), power[weak].sum(), power[edge].sum(),
              travel[count == 1].sum(), travel[count == 2].sum(), travel[count >= 3].sum(),
              shared.sum(), _ratio(shared.sum(), net), np.any((count >= 3) & (count % 2 == 1), 0).mean(),
              abs(np.degrees(g)-90.*gi).mean(), _weighted(f[1:-1], fi, power[1:-1]),
              abs(np.degrees(g)-90.*g0).mean(), _weighted(f, f0, power),
              _ratio(abs(p[1:-1].sum(0)).sum(), abs(p[1:-1]).sum()),
              _ratio(abs(pre.sum(0)).sum(), abs(pre).sum())]
    for c in code:
        values.extend((c[:-1]**2).sum((0, 2)))
        values.extend((c[-1]**2).sum(1))
    for j in (1, 2):
        change = np.degrees(abs(f-angle[j, :-1]))
        diff = (code[0, :-1]-code[j, :-1])**2
        d = diff.sum(1)
        values.extend([change.mean(), _ratio((power*change).sum(), power.sum()),
                       power[change > 45.].sum(), d.sum(), *diff.sum((0, 2)),
                       d[weak].sum(), d[edge].sum(), d[shared > 0.].sum()])
        # Only AQshift has a distinct donor step.
        values.extend(d[np.roll(mask, len(p)//2, axis=0)].sum() if j == 2 else 0.
                      for mask in (weak, edge))
    repeat = np.zeros(len(REPEAT))
    if len(x) >= 10:
        repeat = _repeat(*(_half(x[j::2], scale) for j in (0, 1)))
    return code.reshape(3, -1), np.array(values), repeat, error


def _weighted(radians, fraction, power):
    return _ratio((power*abs(np.degrees(radians)-90.*fraction)).sum(), power.sum())


def _part(ids):
    waves = observe.raw_data()
    n = len(ids)
    codes = np.zeros((n, 3, 336))
    beats = np.empty(n, int)
    rows = np.zeros((n, 2, len(FIELDS)))
    rep = np.zeros((n, 2, len(REPEAT)))
    err = 0.
    with threadpool_limits(1):
        for i, key in enumerate(ids):
            q, r, span, stats = _windows(waves[key])
            beats[i] = len(q)
            if len(q) < 5:
                continue
            for j, (x, scale, block) in enumerate(((q, .05, slice(192)), (r, .02, slice(192, None)))):
                c, rows[i, j], rep[i, j], e = _segment(x, scale, span[:, 2*j:2*j+2], stats)
                codes[i, :, block] = c
                err = max(err, e)
    return ids, beats, codes, rows, rep, err


def _replay(fold):
    diag = np.empty((len(fold), 3, 2, len(passage_design.STATS)))
    valid, refs = passage_design._read(fold, codes=True, diagnostics=diag)
    beats = np.empty(len(fold), int)
    rows = np.empty((len(fold), 2, len(FIELDS)))
    repeat = np.empty((len(fold), 2, len(REPEAT)))
    seen = np.zeros(len(fold), bool)
    error = lengths = 0.
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = np.array_split(np.arange(len(fold)), 100)
        for k, (ids, n, c, x, rep, err) in enumerate(pool.map(_part, jobs), 1):
            if seen[ids].any() or not np.isfinite(c).all():
                raise ValueError("AQ replay coverage or finiteness")
            lengths = max(lengths, float(err))
            for j, name in enumerate(ARMS):
                error = max(error, float(np.max(abs(c[:, j]-refs[name][ids, 336:]))))
            if error >= TOL:
                raise ValueError(f"AQ waveform mismatch {error}")
            seen[ids] = True
            beats[ids], rows[ids], repeat[ids] = n, x, rep
            if k % 20 == 0:
                print("AQ replay", k, "/ 100", error, flush=True)
    if (not seen.all() or not np.isfinite(rows).all() or not np.isfinite(repeat).all()
            or not np.array_equal(beats, diag[:, 0, 0, 0]) or not np.array_equal(beats > 0, valid)):
        raise ValueError("AQ replay support or waveform drift")
    return beats, rows, repeat, error, lengths


def _summary(rows):
    if not len(rows):
        return dict(n=0)
    return dict(n=len(rows), mean=rows.mean(0).tolist(), median=np.median(rows, 0).tolist())


def _groups(beats, rows, rep):
    ok, many = beats >= 5, beats >= 10
    result = dict(supported=_summary(rows[ok]), short=_summary(rows[ok & ~many]),
                  many=_summary(rows[many]), halves=_summary(rep[many]))
    # Whole-fit quartiles are descriptive only. No cutpoint enters a score.
    strata = {}
    for key in ("total_mV", "noise", "boundary_sd_ms", "clock_rms", "sample_clipped"):
        panels = []
        for j in range(2):
            y = rows[:, j, FIELDS.index(key)]
            lo, hi = np.quantile(y[many], [.25, .75])
            panels.append(dict(cuts=[float(lo), float(hi)],
                               low=_summary(rep[many & (y <= lo), j]),
                               high=_summary(rep[many & (y >= hi), j])))
        strata[key] = panels
    return dict(**result, strata=strata)


def audit():
    from .aq_wave_pairs import endpoints

    locked = passage.locked()
    y, fold, _ = passage_fit._inputs()
    observe.verify_raw()
    beats, rows, rep, err, travel = _replay(fold)
    return dict(fields=FIELDS, repeat_fields=REPEAT, blocks=BLOCKS, weak_mV=WEAK,
                records=len(y), no_beats=int((beats == 0).sum()),
                under_five=int(((beats > 0) & (beats < 5)).sum()), beats=int(beats[beats >= 5].sum()),
                max_abs_error=err, max_travel_error=travel, **_groups(beats, rows, rep),
                folds=[endpoints(i, y, fold, locked, beats, rows, rep) for i in FOLDS])


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("aq_wave", audit())
