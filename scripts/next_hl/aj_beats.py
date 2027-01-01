"""Replay AJ on grouped fit. Measure phase leverage and structure lost by marginal medians."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.ndimage import uniform_filter1d
from threadpoolctl import threadpool_limits

from . import observe, steady, steady_fit as fit
from .ai_level import _agreement, _paired, _standard
from .alignment_verify import _beats, _detect
from .c_cube import publish
from .constraint_pairs import _load
from .split import FOLDS

ARMS = ("AJsame", "AC", "AJ", "AJturn", "AJflat")
BASE = ("r", "q", "repeat", "offset", "drift", "rr", "noise", "beats", "share")
KEYS = ("energy_W", "mean_W", "energy_p", "twice_dot", "abs_twice_dot", "repeat_p",
        "flat_cos", "turn_raw", "target", "turn_actual", "hit", "phase_max", "beat_max",
        "inconsistent", "radius", "top", "joint", "broken", "trim_joint", "trim_broken")
FIELDS = BASE + tuple(f"{side}_{key}" for side in "QR" for key in KEYS)


def _norm(x):
    return np.sqrt(np.sum(x*x, axis=-1))


def _scale(x):
    return x / np.sqrt(2*(np.sum(x*x, axis=-1, keepdims=True)+1/144))


def _level(s, moment, ref):
    weights = s*np.abs(s)/np.sqrt(moment+1/144)
    return (weights[..., None, :] @ ref)[..., 0, :]/ref.shape[-2]


def _phase(y, x, rep):
    """All twelve omissions of B. In R recompute both mean and second moment."""
    a = y @ x.transpose(0, 2, 1)
    s, moment = a.mean(1), np.square(a).mean(1)
    p = _level(s, moment, x)
    if rep:
        dropped = _level((12*s[:, None]-a)/11, np.maximum(0., (12*moment[:, None]-a*a)/11),
                         x[:, None])
    else:
        terms = x*(s*np.abs(s)/np.sqrt(moment+1/144))[..., None]
        dropped = (12*p[:, None]-terms)/11
    return p, dropped, (s[:, None] @ x)[:, 0]/len(x[0])


def _joint(z):
    """Squared covariance for ordered pairs differing in BOTH phase and lead, / trace^2."""
    z = z-z.mean(0)
    def gram2(a):
        return np.square(a @ a.swapaxes(-2, -1)).sum()
    energy = np.square(z).sum()
    if energy < 1e-24:
        return 0.
    all_pairs = gram2(z.reshape(len(z), -1))
    within_phase = gram2(z.transpose(1, 0, 2))
    within_lead = gram2(z.transpose(2, 0, 1))
    return (all_pairs-within_phase-within_lead+np.square(np.square(z).sum(0)).sum())/energy**2


def _break(z):
    """One deterministic beat permutation per coordinate. Some shifts coincide."""
    n, t, l = z.shape
    i, j = np.ogrid[:t, :l]
    shift = (7*i+5*j+3*i*j+i*i+2*j*j) % n
    return z[(np.arange(n)[:, None, None]+shift) % n, i, j]


def _geometry(w):
    if len(w) < 5:
        return [np.nan]*7
    flat = w.reshape(len(w), -1)
    m = np.median(flat, 0)
    a = flat-flat.mean(0)
    v = m-flat.mean(0)
    # Distance to the affine hull, a lower bound for every whole-beat convex average.
    residual = v-np.linalg.lstsq(a.T, v, rcond=1e-10)[0] @ a
    e = np.square(flat-m).sum(1)
    i = np.argmax(e)
    trim = np.delete(w, i, axis=0)
    altered = _break(w)
    if not np.array_equal(np.median(altered, 0).ravel(), m):
        raise ValueError("permutation changed a median")
    return [np.linalg.norm(residual), np.sqrt(e.mean()), e[i]/max(e.sum(), 1e-24),
            _joint(w), _joint(altered), _joint(trim), _joint(_break(trim))]


def _block(y, x, rep):
    n = y.shape[1]
    w = ((y-y.mean(1, keepdims=True)) @ x.transpose(0, 2, 1)) @ x/(np.sqrt(n)*x.shape[1])
    p, by_phase, a = _phase(y, x, rep)
    t = np.roll(x, 6, axis=2)
    proj = y @ t.transpose(0, 2, 1)
    turn = _level(proj.mean(1), np.square(proj).mean(1), t)
    gain = lambda v: _norm(p)/np.maximum(np.maximum(_norm(v), _norm(p)/12), 1e-12)
    turned, flat = (v*gain(v)[:, None] for v in (turn, a))
    mw = _scale(np.median(w, 0).ravel()).reshape(n, 12)
    lp, lt, lf = (_scale(np.median(v, 0)) for v in (p, turned, flat))
    cross = 2*mw.sum(0).dot(lp)/np.sqrt(n)
    codes = np.array([mw+v/np.sqrt(n) for v in (lp, lt, lf, 0.)])
    if abs(np.square(codes[0]).sum()-np.square(mw).sum()-lp@lp-cross) >= 2e-10:
        raise ValueError("cross energy")
    phase = _norm(_scale(np.median(by_phase, 0))-lp).max()
    beat = np.nan
    if len(w) > 1:
        idx = ~np.eye(len(p), dtype=bool)
        deleted = np.broadcast_to(p, (len(p), *p.shape))[idx].reshape(len(p), len(p)-1, 12)
        beat = _norm(_scale(np.median(deleted, 1))-lp).max()
    values = [np.square(mw).sum(), n*np.square(mw.mean(0)).sum(), lp@lp, cross, abs(cross),
              _agreement(p), (lp@lf)/max(_norm(lp)*_norm(lf), 1e-24),
              np.square(turn).sum(), np.square(p).sum(), np.square(turned).sum(),
              (_norm(turn) < _norm(p)/12).sum(), phase, beat, *_geometry(w)]
    return codes.reshape(4, -1), values


def _shard(job):
    ids, expected = job
    rows = np.full((len(ids), len(FIELDS)), np.nan)
    err = 0.
    with threadpool_limits(1):
        for j, wave in enumerate(observe.raw_data()[ids]):
            u, r, q = _beats(wave)
            rows[j, BASE.index("beats")] = len(u)
            if not len(u):
                if expected[j].any():
                    raise ValueError("unsupported AJ")
                continue
            b = r/np.sqrt(1+np.square(r).sum(2, keepdims=True))
            cq, qstats = _block(u, b, False)
            cr, rstats = _block(b, u, True)
            diff = np.max(np.abs(np.c_[cq, cr]-expected[j]))
            if not diff < 2e-10:
                raise ValueError("AJ mismatch")
            err = max(err, diff)
            x = wave.astype(float)
            ok, c = _detect(x)
            tr = uniform_filter1d(np.where(ok[:, None], x, 0.), 3, axis=1)
            base = tr[:, c[:, None]+np.arange(-55, -39)].mean(2).T-np.median(tr, axis=1)
            offset = np.median(base, 0)
            rms = lambda v: np.sqrt(np.square(v).mean())
            rows[j] = [rms(r), rms(q), _agreement(b), rms(offset), rms(base-offset),
                       np.median(np.diff(c)) if len(c)>1 else np.nan, rms(x[ok]-tr[ok]),
                       len(u), 12*np.square(b.mean(1)).sum()/max(np.square(b).sum(), 1e-24),
                       *qstats, *rstats]
    return ids, rows, err


def _summary(v):
    out = dict(n=len(v))
    for k, a in zip(FIELDS, v.T, strict=True):
        a = a[np.isfinite(a)]
        if len(a):
            out[k] = [len(a), float(a.sum()), *np.quantile(a, [.5, .9]).tolist()]
    return out


def _fold(i, y, fold, v, locks):
    valid = fold == i
    yy, values = y[valid].astype(bool), v[valid]
    raw, _ = _load(ARMS, i, yy.shape, locks)
    ok = np.isfinite(v).all(1)
    controls = _standard(v[:, :len(BASE)], ~valid & ok)[valid]
    heads = {}
    for col, group, pool in ((2, "STTC_MI", yy[:, 1]), (4, "HYP_no_STTC", ~yy[:, 2])):
        scores = raw[:, :, col].T
        pos, neg = (np.flatnonzero(pool & mask & ok[valid]) for mask in (yy[:, col], ~yy[:, col]))
        triples = _paired(pos, neg, yy, scores, controls)
        clean = np.all(values[triples][:, :, [FIELDS.index(k+"_top") for k in "QR"]] <= .5, axis=(1, 2))
        heads[group] = {}
        for name, rows in (("all", triples), ("clean", triples[clean])):
            p, a, b = rows.T
            stats = dict(n=len(p), negatives=len(np.unique([a, b])),
                         gap=[float(np.abs(scores[p, 0]-scores[x, 0]).sum()) for x in (a, b)])
            measures = dict(zip(FIELDS, values.T, strict=True))
            for side in "QR":
                for prefix in ("", "trim_"):
                    key = side+"_"+prefix
                    measures[key+"excess"] = measures[key+"joint"]-measures[key+"broken"]
            for key, m in measures.items():
                d, e = (np.abs(m[p]-m[x]) for x in (a, b))
                stats[key] = [float(d.sum()), float(e.sum()), float((e<d).sum()+.5*(e==d).sum())]
            heads[group][name] = stats
    return heads


def run():
    y, fold, _ = fit._inputs()
    locks = steady.locked()
    support, codes = fit.design._read(fold, codes=True)
    v = np.full((len(y), len(FIELDS)), np.nan)
    seen = np.zeros(len(y), bool)
    maximum = 0.
    with ProcessPoolExecutor(4) as pool:
        jobs = ((ids, np.stack([codes[k][ids] for k in fit.design.CODES], 1))
                for _, ids in observe.chunks(fold))
        for j, (ids, rows, err) in enumerate(pool.map(_shard, jobs), 1):
            if seen[ids].any() or len(np.unique(ids)) != len(ids):
                raise ValueError("row order")
            seen[ids], v[ids], maximum = True, rows, max(maximum, err)
            if j % 10 == 0:
                print("AJ beat replay", j, flush=True)
    n, share = v[:, BASE.index("beats")], v[:, BASE.index("share")]
    good = np.isfinite(v).all(1)
    if not seen.all() or not np.array_equal(n>0, support) or n.sum() != 195714:
        raise ValueError("support drift")
    stats = dict(max_error=maximum, beats=int(n.sum()), supported=int(support.sum()))
    for name, mask in (("all", support), ("high", share >= .75), ("low", share < .75),
                       ("eligible", good), ("CD", good & (y[:, 4]==1) & (y[:, 3]==1)
                        & (y[:, 2]==0) & (y[:, 1]==0))):
        stats[name] = _summary(v[mask])
    stats["folds"] = [_fold(i, y, fold, v, locks) for i in FOLDS]
    publish("aj_beats", stats)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
