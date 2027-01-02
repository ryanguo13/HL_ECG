"""Grouped-fit AM diagnostics, replaying saved products. No new candidate or fit."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from policies.candidates.next_al.features import _al_interpolate, _al_offsets
from policies.candidates.next_am.features import _am_products
from . import clock, clock_fit as fit, observe
from .ak_beats import _cos, _windows
from .split import PRIVATE

ROWS = PRIVATE / "am_beats" / "rows.npz"
SLICES = (slice(0, 192), slice(192, 336))
I, J = np.triu_indices(12, 1)


def _profile(v):
    """Inspect slope power within one AM window. Pool energies for shape only."""
    w = np.diff(v, axis=1)**2
    m = w.shape[1]
    t = (np.arange(m)+.5)/m
    mass = w.sum(1)
    energy = mass.sum(1, keepdims=True)
    moment = np.einsum("bij,i->bj", w, t)
    common = moment.sum(1, keepdims=True)/np.maximum(energy, 1e-12)
    local = moment/np.maximum(mass, 1e-24)
    gain = mass/(mass+energy/144.+1e-12)
    delta = np.where(energy > 1e-12, local-common, 0.)
    position = np.median(gain*delta, axis=0)
    total = mass.sum(0)
    p = w.sum(0)/np.maximum(total, 1e-24)
    center = t @ p
    # Directly inspect how often the largest single slope drives the first moment.
    index = w.argmax(1)
    peak = w.max(1)
    share = peak/np.maximum(mass, 1e-24)
    strong = (mass >= energy/144.) & (energy > 1e-12)
    less = (moment-t[index]*peak)/np.maximum(mass-peak, 1e-24)
    good = strong & (mass-peak > 1e-12)
    gap = abs(less-local)
    # A simple valley depth, maximum across internal gaps. A plateau has zero depth.
    left = np.maximum.accumulate(p, axis=0)
    right = np.maximum.accumulate(p[::-1], axis=0)[::-1]
    valley = (np.minimum(left, right)-p).max(0)
    distance = abs(t[:, None]-center)
    supported = (total >= total.sum()/144.) & (total > 1e-12)
    def avg(a, mask):
        return a[mask].mean() if mask.any() else np.nan
    weak = ~strong
    power = np.square(gain*delta)
    stats = dict(power=energy.mean(), weak=weak.mean(),
                 weak_share=power[weak].sum()/max(power.sum(), 1e-24),
                 top=avg(share, strong), remove_top=avg(gap, good),
                 gain=avg(gain, strong), early=(position < 0).mean(),
                 offset=np.linalg.norm(position), concentration=avg((p*p).sum(0), supported),
                 valley=avg(valley, supported), tail=avg((p*(distance > .3)).sum(0), supported),
                 spread=avg((p*distance**2).sum(0), supported))
    return stats, (position, total, center, p, supported)


def _contrast(x, y):
    """Choose lead pairs on half x only. Compare their entire distributions on y."""
    a, e, c, p, valid = x
    b, f, d, q, other = y
    pairs = valid[I] & valid[J] & (abs(c[I]-c[J]) <= .03)
    pairs &= np.maximum(e[I], e[J]) <= 2.*np.minimum(e[I], e[J])
    i, j = I[pairs], J[pairs]
    # Require measurable energies in the second half but do not match on its timing.
    keep = (f[i] > 1e-12) & (f[j] > 1e-12)
    i, j = i[keep], j[keep]
    mask = valid & other
    def spatial(v, w):
        return _cos(v[mask]-v[mask].mean(), w[mask]-w[mask].mean()) if mask.sum() >= 3 else np.nan
    out = dict(signed=_cos(a, b), unsigned=_cos(abs(a), abs(b)), centered=spatial(abs(a), abs(b)),
               energy=spatial(e, f), timing=spatial(c, d), pairs=len(i), eligible=len(keep))
    if len(i):
        def parts(u):
            dif = u[:, i]-u[:, j]
            cdf = dif.cumsum(0)[:-1]
            # The mean of the cumulative contrast is entirely determined by centroids.
            return cdf-cdf.mean(0), .5*abs(dif).sum(0), abs(cdf).sum(0)/len(u)
        v, tx, wx = parts(p)
        w, ty, wy = parts(q)
        first, second = abs(c[i]-c[j]), abs(d[i]-d[j])
        if (wx+1e-12 < first).any() or (wy+1e-12 < second).any():
            raise ValueError("Centroid distance exceeds transport")
        out.update(gap=first.mean(), hold_gap=second.mean(), tv=tx.mean(), hold_tv=ty.mean(),
                   crossing=(wx-first).mean(), hold_crossing=(wy-second).mean(),
                   direction=_cos(v, w), shape_energy=(v*v).sum(), repeat_inner=(v*w).sum(),
                   hold_energy=(w*w).sum(), contrast_sign=((v*w).sum(0) > 0).mean())
    return out


def _describe(q, r):
    eq, er = _al_offsets(q), _al_offsets(r)
    u, v = _al_interpolate(q, eq), _al_interpolate(r, er)
    stats = np.empty((3, 2, 19))
    codes = _am_products(u, v, stats)
    out, profile = {}, []
    for i, (side, x, e, clip) in enumerate((("Q", u[:, -8:], eq[:, 1], eq[:, 1] < 0),
                                           ("R", v[:, :6], er[:, 0], er[:, 0] > 0))):
        obs, z = _profile(x)
        profile.append(z)
        if not np.allclose(z[0], stats[0, 1-i, 7:], atol=2e-12, rtol=0):
            raise ValueError("Wrong end used for AM timing")
        a, b, c = codes[:, SLICES[i]]
        # The AM block named Q uses the timing of R and conversely.
        if not np.allclose((a-c) @ (a-c), 4.*np.square(a.reshape(-1, 12)[:, stats[0, i, 7:] < 0]).sum(),
                           rtol=0, atol=1e-12):
            raise ValueError("Signed timing energy mismatch")
        obs.update(clip=clip.mean(), bound=(abs(e) == 1.).mean(), motion=np.sqrt((e*e).mean()),
                   length=np.linalg.norm(a), abs_cos=_cos(a, c), turn_cos=_cos(a, b),
                   abs_diff=np.linalg.norm(a-c), turn_diff=np.linalg.norm(a-b))
        out.update({side+"_"+k: val for k, val in obs.items()})
    return out, profile, codes, stats


def _record(wave, expected, reference):
    q, r, span, row = _windows(wave)
    k = len(q)
    if k != reference[0, 0, 0]:
        raise ValueError("AM beat count mismatch")
    if k < 5:
        if expected.any():
            raise ValueError("Missing fallback")
        return row, 0.
    stats, _, codes, diag = _describe(q, r)
    error = max(abs(codes-expected).max(), abs(diag-reference).max())
    if not error < 2e-10 or not np.all(span[:, 2]-span[:, 1] == 22.):
        raise ValueError("AM replay failed")
    row.update(stats)
    for i, (s, v) in enumerate(zip("QR", (q, r), strict=True)):
        row[s+"_amp"] = np.sqrt(np.square(v).mean())
        row[s+"_width"] = np.median(span[:, 2*i+1]-span[:, 2*i])
    if k >= 10:
        for tag, first, second in (("odd", slice(None, None, 2), slice(1, None, 2)),
                                   ("half", slice(None, k//2), slice(k//2, None))):
            a, p, x, _ = _describe(q[first], r[first])
            b, u, y, _ = _describe(q[second], r[second])
            for i, s in enumerate("QR"):
                v, w = x[:, SLICES[i]], y[:, SLICES[i]]
                part = _contrast(p[i], u[i])
                part.update(main=_cos(v[0], w[0]), absolute=_cos(v[2], w[2]),
                            difference=_cos(v[0]-v[2], w[0]-w[2]),
                            wrong_difference=_cos(v[0]-v[1], w[0]-w[1]))
                for key in ("clip", "motion", "length", "power", "abs_diff", "offset", "top"):
                    l, r_value = a[s+"_"+key], b[s+"_"+key]
                    part[key+"_gap"] = abs(l-r_value)
                    part[key+"_sum"] = l+r_value
                row.update({tag+"_"+s+"_"+key: v for key, v in part.items()})
    return row, error


def _shard(job):
    ids, expected, reference = job
    with threadpool_limits(1):
        return ids, [_record(*args) for args in zip(observe.raw_data()[ids], expected, reference, strict=True)]


def replay(workers=4):
    clock.locked()
    y, fold, _ = fit._inputs()
    diag = np.empty((len(y), 3, 2, len(fit.design.STATS)))
    valid, codes = fit.design._read(fold, codes=True, diagnostics=diag)
    seen, data, error = np.zeros(len(y), bool), dict(fold=fold.copy()), 0.
    with ProcessPoolExecutor(workers) as pool:
        jobs = ((idx, np.stack([codes[k][idx, 336:] for k in fit.design.CODES[:3]], 1), diag[idx])
                for _, idx in observe.chunks(fold))
        for j, (idx, records) in enumerate(pool.map(_shard, jobs), 1):
            if seen[idx].any() or len(np.unique(idx)) != len(idx):
                raise ValueError("Repeated holdout")
            seen[idx] = True
            for i, (rec, err) in zip(idx, records, strict=True):
                error = max(error, err)
                for key, val in rec.items():
                    data.setdefault(key, None)
                    if data[key] is None:
                        data[key] = np.full(len(y), np.nan)
                    data[key][i] = val
            if j % 10 == 0:
                print(j, "AM beat shards, max error", error, flush=True)
    beats = data["beats"]
    if (not seen.all() or not np.array_equal(valid, beats > 0) or beats.sum() != 195714
            or len(beats) != 17072 or np.sum(beats >= 5) != 17033):
        raise ValueError("AM support changed")
    observe.save(ROWS, **data, max_error=error)


if __name__ == "__main__":
    with threadpool_limits(1):
        replay()
