"""Replay AL on the existing grouped fit. Only scalar diagnostics leave each strip."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from policies.candidates.next_al.features import (
    _al_interpolate, _al_match, _al_medians, _al_offsets,
)
from . import observe, warp, warp_fit as fit
from .ak_beats import _cos, _windows
from .split import PRIVATE


ROWS = PRIVATE / "al_beats" / "rows.npz"
TOL = 2e-10
ARMS = ("AL", "ALshift", "ALflip", "ALsame")


def _angle(cosine):
    return np.degrees(np.arccos(np.clip(cosine, -1., 1.)))


def _geometry(codes):
    """Angles of the two transverse directions and of the actual input changes."""
    a, b, flip, s = codes
    length = np.linalg.norm(s)
    if not length or np.array_equal(a, s):
        return {}
    u = s/length
    p, q = a-(u @ a)*u, b-(u @ b)*u
    transverse = _cos(p, q)
    return dict(angle=_angle(transverse), cosine=transverse,
                delta_angle=_angle(_cos(a-s, b-s)), flip_angle=_angle(_cos(a-s, flip-s)),
                base_angle=_angle(_cos(a, s)), delta2=np.sum((a-s)**2))


def _clock(e, span, n):
    """Signed displacement errors, not anchor labels. span is in milliseconds."""
    width = np.diff(span, axis=1).ravel()
    if np.any(width <= 0) or np.any(np.abs(e) > 1.):
        raise ValueError("Invalid AL displacement or I window")
    mid = span.mean(1)
    scale = width/(n-1)
    shift = e.mean(1)*scale
    stretch = (e[:, 1]-e[:, 0])*scale/2
    # Outside the sampled interval only the two endpoints can be clipped.
    out = np.column_stack((e[:, 0] > 0, (n-1)-e[:, 1] > n-1))
    edge = np.abs(e) == 1.
    retained = np.where(out, 0., e)
    sq = np.square(e).sum()
    if not np.isclose(2.*np.sum(shift**2+stretch**2), np.square(e*scale[:, None]).sum()):
        raise ValueError("Translation/stretch decomposition")
    def match(a, b):
        return _cos(a-a.mean(), b-b.mean())
    return dict(start_sd=span[:, 0].std(), end_sd=span[:, 1].std(),
                width=np.median(width), width_sd=width.std(), mid_sd=mid.std(),
                edge0=edge[:, 0].sum(), edge1=edge[:, 1].sum(),
                clip0=out[:, 0].sum(), clip1=out[:, 1].sum(),
                clip_any=out.any(1).sum(), clip_both=out.all(1).sum(),
                edge_any=edge.any(1).sum(), edge_clip=(edge & out).sum(),
                edge_rate=edge.any(1).mean(), clip_rate=out.any(1).mean(),
                lost=np.square(e[out]).sum()/sq if sq else np.nan,
                shift_ms=np.sqrt(np.mean(shift**2)), stretch_ms=np.sqrt(np.mean(stretch**2)),
                shift_share=np.square(shift).sum()/max(1e-24, np.sum(shift**2+stretch**2)),
                mid_match=match(mid, shift), span_match=match(width, stretch),
                mid_other=match(mid, np.roll(shift, -(len(e)//2))),
                span_other=match(width, np.roll(stretch, -(len(e)//2))),
                start_in=(-retained[:, 0]*scale).mean(), end_in=(retained[:, 1]*scale).mean())


def _scatter(v):
    """Voltage scatter excluding lead-specific DC offsets, using the same axes."""
    a = v-v.mean(1, keepdims=True)
    return np.square(a-a.mean(0)).sum((1, 2))


def _block(codes, x, z, wrong, e, span):
    before, after, other = map(_scatter, (x, z, wrong))
    total = before.sum()
    stats = dict(amp=np.sqrt(np.square(x).mean()), **_geometry(codes), **_clock(e, span, x.shape[1]))
    if total > 1e-24:
        stats.update(top=before.max()/total, reduction=1.-after.sum()/total,
                     other=1.-other.sum()/total, advantage=(other.sum()-after.sum())/total)
    return stats


def _lead_time(v):
    """Location of within-lead slope energy on the supplied, normalized phase grid."""
    w = np.square(np.diff(v, axis=1))
    total = w.sum(1)
    t = (np.arange(w.shape[1])+.5)/w.shape[1]
    moment = np.einsum("kjl,j->kl", w, t)
    valid = (total > 1e-18).all(0)
    loc = np.divide(moment, total, out=np.zeros_like(moment), where=total > 1e-18)
    return loc, valid


def _timing_residual(v):
    """Voltage along a timing tangent after removing level, amplitude and common shift.

    For each lead subtract the time mean, take an independent median template
    and orthogonalize its derivative to its amplitude. Remove one pooled clock
    per beat in the joint lead space *before* normalizing projections by the
    individual tangent lengths. No division by squared weak-lead amplitudes.
    """
    v = v-v.mean(1, keepdims=True)
    h = np.median(v, axis=0)
    h -= h.mean(0)
    g = np.gradient(h, axis=0)
    g -= g.mean(0)
    g -= h*(g*h).sum(0)/np.maximum((h*h).sum(0), 1e-24)
    strength = np.square(g).sum(0)
    dot = np.einsum("kjl,jl->kl", v-h, g)
    dot -= dot.sum(1, keepdims=True)*strength/max(strength.sum(), 1e-24)
    r = np.divide(dot, np.sqrt(strength), out=np.zeros_like(dot), where=strength > 1e-18)
    return r-r.mean(0)


def _local(q, r):
    """Last half of Q and first half of R. Never difference across the gap."""
    tail, early = q[:, 8:], r[:, :6]
    a, b = map(_timing_residual, (tail, early))
    return (_lead_time(tail), _lead_time(early)), a, b


def _coupling(a, b):
    """Scalar within-strip checks with a joint, cyclic beat or lead reassignment."""
    return dict(same=_cos(a, b), other=_cos(a, np.roll(b, -(len(a)//2), axis=0)),
                lead=_cos(a, np.roll(b, 6, axis=1)))


def _profile(x, y):
    """Correlation of signed beat fluctuations in each measurable lead."""
    norm = np.sqrt(np.square(x).sum(0)*np.square(y).sum(0))
    return np.divide((x*y).sum(0), norm, out=np.zeros_like(norm), where=norm > 1e-18), norm > 1e-18


def _spatial(a, b):
    """Remove the common location and compare only leads supported in both halves."""
    x, y = a[0], b[0]
    valid = a[1] & b[1]
    if valid.sum() < 3:
        return np.nan
    x, y = x[valid], y[valid]
    return _cos(x-x.mean(), y-y.mean())


def _shape(pair):
    return [(v.mean(0), ok) for v, ok in pair]


def _repeat(a, b):
    stats = {}
    for j, side in enumerate("QR"):
        x, y = a[0][j], b[0][j]
        for label, p, q in (("same", x[3], y[3]), ("aligned", x[0], y[0]),
                            ("change", x[0]-x[3], y[0]-y[3]),
                            ("other", x[1]-x[3], y[1]-y[3]),
                            ("flip", x[2]-x[3], y[2]-y[3])):
            stats[side+"_"+label] = _cos(p, q)
    for tag, left, right in zip(("raw", "reg"), a[1:], b[1:], strict=True):
        u, v = _shape(left[0]), _shape(right[0])
        for side, x, y in zip("QR", u, v, strict=True):
            stats[side+"_"+tag+"_time"] = _spatial(x, y)
            stats[side+"_"+tag+"_wrong"] = _spatial(x, tuple(np.roll(w, 6) for w in y))
        stats[tag+"_across"] = (_spatial(u[0], v[1])+_spatial(v[0], u[1]))/2
        for name, index in (("pair", 0), ("broken", 1)):
            def profile(z):
                x, y = z[1:]
                return _profile(x, np.roll(y, -(len(y)//2), axis=0) if index else y)
            stats[tag+"_"+name] = _spatial(profile(left), profile(right))
    return stats


def _replay(q, r, diagnostics=None):
    errors = _al_offsets(q), _al_offsets(r)
    other = (np.arange(len(q))+len(q)//2) % len(q)
    reg = tuple(_al_interpolate(v, e) for v, e in zip((q, r), errors, strict=True))
    wrong = tuple(_al_interpolate(v, e[other]) for v, e in zip((q, r), errors, strict=True))
    s, a, b = _al_medians(q, r), _al_medians(*reg), _al_medians(*wrong)
    codes = tuple(_al_match(s[j], a[j], b[j], errors[j],
                            None if diagnostics is None else diagnostics[:, j]) for j in range(2))
    return codes, reg, wrong, errors


def _half(q, r):
    codes, reg, _, _ = _replay(q, r)
    return codes, _local(q, r), _local(*reg)


def _record(wave, expected, reference):
    q, r, span, stats = _windows(wave)
    k = len(q)
    if not k:
        if expected.any() or reference.any():
            raise ValueError("Nonzero AL without I support")
        return stats, 0.
    check = np.zeros_like(reference)
    codes, reg, wrong, errors = _replay(q, r, check)
    error = max(np.max(abs(np.column_stack(codes)-expected)), np.max(abs(check-reference)))
    if not error < TOL or not np.all(span[:, 2]-span[:, 1] == 22.):
        raise ValueError(f"AL replay error or different phase windows: {error}")
    if k < 5:
        return stats, error
    def add(prefix, row):
        stats.update({prefix+name: value for name, value in row.items()})
    for j, (side, x) in enumerate(zip("QR", (q, r), strict=True)):
        add(side+"_", _block(codes[j], x, reg[j], wrong[j], errors[j], span[:, 2*j:2*j+2]))
    stats["gap_ms"] = 22.+stats["Q_end_in"]+stats["R_start_in"]
    for key, pair in (("raw", (q, r)), ("reg", reg), ("wrong", wrong)):
        _, x, y = _local(*pair)
        add(key+"_", _coupling(x, y))
    if k >= 10:
        for tag, left, right in (("odd", slice(None, None, 2), slice(1, None, 2)),
                                 ("half", slice(None, k//2), slice(k//2, None))):
            add(tag+"_", _repeat(_half(q[left], r[left]), _half(q[right], r[right])))
    return stats, error


def _shard(job):
    ids, expected, counts = job
    with threadpool_limits(1):
        return ids, [_record(x, old, ref) for x, old, ref in
                     zip(observe.raw_data()[ids], expected, counts, strict=True)]


def replay(workers=4):
    y, fold, _ = fit._inputs()
    warp.locked()
    if tuple(fit.design.CODES) != ARMS:
        raise ValueError("Changed order of AL arms")
    counts = np.empty((len(y), 3, 2, len(fit.design.STATS)))
    support, codes = fit.design._read(fold, codes=True, diagnostics=counts)
    seen, data, error = np.zeros(len(fold), bool), dict(fold=fold.copy()), 0.
    with ProcessPoolExecutor(workers) as pool:
        jobs = ((ids, np.stack([codes[k][ids] for k in ARMS], 1), counts[ids])
                for _, ids in observe.chunks(fold))
        for j, (ids, records) in enumerate(pool.map(_shard, jobs), 1):
            if seen[ids].any() or len(np.unique(ids)) != len(ids):
                raise ValueError("Repeated row")
            seen[ids] = True
            for i, (rec, err) in zip(ids, records, strict=True):
                error = max(error, err)
                for key, value in rec.items():
                    if key not in data:
                        data[key] = np.full(len(y), np.nan)
                    data[key][i] = value
            if j % 10 == 0:
                print("AL beat replay", j, "max error", error, flush=True)
                for key in ("odd_Q_reg_time", "odd_R_reg_time", "odd_reg_across", "odd_reg_pair",
                            "odd_reg_broken", "raw_same", "reg_same", "reg_other", "reg_lead"):
                    print(key, round(float(np.nanmean(data[key][seen])), 5), flush=True)
    beats = data["beats"]
    if (not seen.all() or not np.array_equal(support, beats > 0) or not np.array_equal(beats, counts[:, 0, 0, 0])
            or beats.sum() != 195714 or len(beats) != 17072 or np.sum(beats >= 5) != 17033):
        raise ValueError("Different AL support")
    observe.save(ROWS, **data, max_error=error)
    return data, error


if __name__ == "__main__":
    with threadpool_limits(1):
        replay()
