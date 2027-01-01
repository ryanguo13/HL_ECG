"""Descriptive replay of I windows and AK on grouped fit. No resampling beyond I."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.ndimage import uniform_filter1d
from threadpoolctl import threadpool_limits

from policies.candidates.next_ak.features import _ak_pool, _ak_scatter, _ak_shift
from . import observe, scatter, scatter_fit as fit
from .alignment_verify import _detect, _phases, _qrs
from .split import PRIVATE


ROWS = PRIVATE / "ak_beats" / "rows.npz"
ARMS = ("AK", "AKshift", "AKdiag", "AKsame")
TOL = 2e-10


def _windows(wave):
    """Original A/I sampler. Keep measured endpoint offsets relative to A's centroid."""
    x = np.asarray(wave, dtype=np.float64, order="C")
    ok, centers = _detect(x)
    trace = uniform_filter1d(np.where(ok[:, None], x, 0.), 3, axis=1)
    last = np.median(np.diff(centers)) if len(centers) > 1 else 500.
    qv, rv, windows, bases = [], [], [], []
    for j, c in enumerate(centers):
        beat = trace[:, c-80:c+81]
        base = beat[:, 25:41].mean(1)
        segment = _qrs(beat-base[:, None], ok.sum())
        if segment is None:
            continue
        qrs, off = segment
        follow = j+1 < len(centers)
        rr = centers[j+1]-c if follow else last
        anchor = c-80 + off
        start, stop = anchor+10, anchor+min(200, int(11*rr/20))
        if follow:
            stop = min(stop, centers[j+1]-60)
        if stop >= 5000 or stop-start < 30:
            continue
        qv.append(_phases(qrs, 16))
        rv.append(_phases(trace[:, start:stop+1], 12)-base)
        windows.append([off-80-qrs.shape[1], off-81, start-c, stop-c])
        bases.append(base)
    stats = dict(beats=len(qv), detected=len(centers))
    if qv:
        def rms(y):
            return np.sqrt(np.mean(y*y))
        offset = np.median(bases, axis=0)
        stats.update(bpm=30000/last if len(centers) > 1 else np.nan,
                     noise=rms(x[ok]-trace[ok]), drift=rms(bases-offset),
                     offset=rms(offset-np.median(trace, axis=1)))
    return (np.array(qv).reshape(-1, 16, 12), np.array(rv).reshape(-1, 12, 12),
            2.*np.array(windows).reshape(-1, 4), stats)


def _cos(x, y):
    x, y = x.ravel(), y.ravel()
    scale = np.sqrt((x @ x)*(y @ y))
    return (x @ y)/scale if scale > 1e-24 else np.nan


def _axis(v):
    n = np.linalg.norm(v)
    return v/n if n > 1e-12 else np.zeros_like(v)


def _tangent(x, span, *, clipped=False):
    """Scalar projection diagnostics only. Do not shift, stretch or correct any beat."""
    k, n, _ = x.shape
    h = np.median(x, axis=0)
    d = (x-h).reshape(k, -1)
    if clipped:
        d = _ak_scatter(d)
    power = (d*d).sum()
    if power < 1e-24:
        return {}
    # Both W and the voltage check are temporal contrasts. Center derivatives too.
    g = np.gradient(h, axis=0)
    a = _axis(h.ravel())
    directions = []
    for v in (g, g*np.linspace(-.5, .5, n)[:, None]):
        f = (v-v.mean(0)).ravel()
        directions.append(f-(f @ a)*a)
    t, s = directions
    b = _axis(t)
    c = _axis(s-(s @ b)*b)
    def pct(z, basis):
        return np.square(z @ basis).sum()/power
    measures = dict(level=pct(d, a), translation=pct(d, b), stretch=pct(d, c))
    measures["time"] = measures["translation"]+measures["stretch"]
    if clipped:
        broken = _ak_shift(d)
        measures["broken_time"] = pct(broken, b)+pct(broken, c)
    # A linearly changing delay across a window has coefficients (midpoint, width).
    # Compute the Frobenius cosine from contractions, never a corrected trajectory.
    if np.all(span == span[0]):
        return measures
    u = np.column_stack((span.mean(1), span[:, 1]-span[:, 0]))
    u -= u.mean(0)
    v = np.stack(directions)
    score = d @ v.T
    denom = np.sqrt(power*max(0., ((u.T @ u)*(v @ v.T)).sum()))
    if denom > 1e-24:
        measures.update(match=np.sum(score*u)/denom,
                        wrong=np.sum(score*np.roll(u, k//2, axis=0))/denom)
    return measures


def _split(x, y):
    """Estimate both medians, both radii and both scatter operators independently."""
    def one(z):
        codes = _ak_pool(z, ARMS)
        u = z.reshape(len(z), -1)
        h = np.median(u, axis=0)
        l = _ak_scatter(u-h)
        return (h, *(codes[key]-codes["AKsame"] for key in ARMS[:3])), l
    a, l = one(x)
    b, r = one(y)
    stats = {name: _cos(s, t) for name, s, t in zip(("h", "delta", "shift", "diag"), a, b, strict=True)}
    # Cosine of the off-diagonal scatter entries without forming a d-by-d matrix.
    def off(s, t):
        return np.square(s @ t.T).sum() - np.square(s).sum(0) @ np.square(t).sum(0)
    for key, s, t in (("scatter", l, r), ("broken", _ak_shift(l), _ak_shift(r))):
        norm = np.sqrt(max(0., off(s, s))*max(0., off(t, t)))
        stats[key] = off(s, t)/norm if norm > 1e-24 else np.nan
    return stats


def _block(w, voltage, span):
    k = len(w)
    codes = _ak_pool(w, ARMS)
    stats = dict(amp=np.sqrt(np.square(voltage).mean()), start_sd=span[:, 0].std(),
                 end_sd=span[:, 1].std(), width_sd=(span[:, 1]-span[:, 0]).std(),
                 mid_sd=span.mean(1).std(), width=np.median(span[:, 1]-span[:, 0]))
    def add(prefix, values):
        stats.update({prefix+key: value for key, value in values.items()})
    if k >= 5:
        z = w.reshape(k, -1)
        d = z-np.median(z, axis=0)
        distance = np.square(d).sum(1)
        extreme = np.argmax(distance)
        limited = np.square(_ak_scatter(d)).sum(1)
        delta = codes["AK"]-codes["AKsame"]
        stats.update(top=distance.max()/max(1e-24, distance.sum()),
                     limited_top=limited.max()/max(1e-24, limited.sum()), delta2=delta @ delta)
        add("", _tangent(w, span))
        add("clip_", _tangent(w, span, clipped=True))
        add("mv_", _tangent(voltage-voltage.mean(1, keepdims=True), span))
        if k >= 6:
            keep = np.arange(k) != extreme
            trim = _ak_pool(w[keep], ("AK",))
            stats["trim_delta"] = _cos(delta, trim["AK"]-trim["AKsame"])
            add("trim_", _tangent(w[keep], span[keep]))
        if k >= 10:
            add("odd_", _split(w[::2], w[1::2]))
            add("half_", _split(w[:k//2], w[k//2:]))
    return np.stack([codes[name] for name in ARMS]), stats


def _record(wave, expected):
    q, r, span, stats = _windows(wave)
    if not len(q):
        if expected.any():
            raise ValueError("Nonzero AK without I support")
        return stats, 0.
    u = q/np.sqrt(np.square(q).sum(2, keepdims=True)+12*.05**2)
    z = np.tanh(r/.1)
    b = z/np.sqrt(1+np.square(z).sum(2, keepdims=True))
    blocks = []
    for key, y, x, v, t in (("Q", u, b, q, span[:, :2]), ("R", b, u, r, span[:, 2:])):
        w = ((y-y.mean(1, keepdims=True)) @ x.swapaxes(1, 2)) @ x/(x.shape[1]*np.sqrt(y.shape[1]))
        codes, values = _block(w, v, t)
        blocks.append(codes)
        stats.update({key+"_"+name: value for name, value in values.items()})
    error = np.max(abs(np.column_stack(blocks)-expected))
    if not error < TOL:
        raise ValueError(f"AK replay error {error}")
    return stats, error


def _shard(job):
    ids, expected = job
    with threadpool_limits(1):
        return ids, [_record(wave, ref) for wave, ref in zip(observe.raw_data()[ids], expected, strict=True)]


def replay():
    y, fold, _ = fit._inputs()
    scatter.locked()
    counts = np.empty((len(y), 3, 2, len(fit.design.STATS)))
    support, codes = fit.design._read(fold, codes=True, diagnostics=counts)
    seen = np.zeros(len(fold), bool)
    data = dict(fold=fold.copy())
    error = 0.
    with ProcessPoolExecutor(5) as pool:
        jobs = ((ids, np.stack([codes[k][ids] for k in ARMS], 1)) for _, ids in observe.chunks(fold))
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
                print("AK beats", j, "max error", error, flush=True)
                for side in "QR":
                    print(side, {k: round(float(np.nanmean(data[side+"_"+k][seen])), 4)
                                 for k in ("time", "match", "wrong", "mv_time", "mv_match", "mv_wrong",
                                           "clip_time", "clip_broken_time", "odd_h", "odd_delta")}, flush=True)
    beats = data["beats"]
    if (not seen.all() or not np.array_equal(support, beats > 0) or not np.array_equal(beats, counts[:, 0, 0, 0])
            or beats.sum() != 195714 or len(beats) != 17072 or np.sum(beats >= 5) != 17033):
        raise ValueError("Different AK support")
    observe.save(ROWS, **data, max_error=error)
    return data, error


if __name__ == "__main__":
    with threadpool_limits(1):
        replay()
