"""Grouped-fit diagnostics of AO's existing predictions. No classifier or new policy."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from policies.candidates.next_al.features import _al_interpolate, _al_offsets
from policies.candidates.next_ao.features import _ao_predict, _ao_products
from . import innovation, innovation_design, nested, observe
from .af_threshold import _arm
from .ak_beats import _windows
from .an_local import _triples
from .c_cube import publish
from .split import FOLDS


def _unit(x, axis):
    d = np.linalg.norm(x, axis=axis, keepdims=True)
    return np.divide(x, d, out=np.zeros_like(x), where=d > 1e-12)


def _cos(a, b):
    return float(np.sum(_unit(a, None)*_unit(b, None)))


def _power(x):
    return float(np.sum(x*x))


def _timing(p, e, trim=False):
    """Decompose error into mutually orthogonal tangent projections, on the same rows.

    One gain per lead, then one common clock, then differential clocks. These are
    descriptive in-sample ceilings. No change to the measured voltages.
    """
    g = np.gradient(p, axis=1)
    if trim:
        p, e, g = (x[:, 1:-1] for x in (p, e, g))
    axis = (0, 1)
    a = _unit(p, axis)
    g = g-a*np.sum(a*g, axis=axis, keepdims=True)
    c = _unit(g, None)
    t = _unit(g, axis)
    den = max(_power(e), 1e-24)
    gain = _power(np.sum(e*a, axis=axis))/den
    common = np.sum(c*e)**2/den
    individual = _power(np.sum(e*t, axis=axis))/den
    out = np.array([gain, common, individual-common, 1.-gain-individual])
    if out.min() < -1e-10:
        raise ValueError("AO error projections do not form an orthogonal partition")
    return out


def _span(z, p, e):
    """Optimistic instantaneous LS floor and additional unique local tangent.

    Singular vectors from every beat of this strip, including the measured
    beat. The projection does not claim to predict a future beat.
    """
    d = np.diff(z[:, :, [0, 1, 6, 7, 8, 9, 10, 11]], axis=1)
    x = d.reshape(-1, 8)
    keep = np.stack([np.delete(np.arange(8), j) for j in range(2, 8)])
    a = x[:, keep].transpose(1, 0, 2)
    u, s, _ = np.linalg.svd(a, full_matrices=False)
    u *= (s > 1e-10)[:, None, :]
    y = x[:, 2:].T
    g = np.gradient(p, axis=1).reshape(-1, 6).T
    def orthogonal(v):
        return v-(u @ (u.transpose(0, 2, 1) @ v[..., None]))[..., 0]
    w, t = orthogonal(y), _unit(orthogonal(g), 1)
    floor = _power(w)
    den = max(_power(e), 1e-24)
    # AO changes coefficients across beats. A single in-sample projection is
    # a different model, so compare the two energies without imposing an order.
    return np.array([floor/den, _power(np.sum(w*t, axis=1))/den,
                     floor/max(_power(y), 1e-24)])


def _shape(p):
    # Only scalar diagnostics of repeated relative chest amplitudes. Center on
    # each strip's average proportions, weight each phase by its vector length.
    r = np.linalg.norm(p, axis=2, keepdims=True)
    ratio = np.divide(abs(p), r, out=np.zeros_like(p), where=r > 1e-12)
    center = (ratio*r**2).sum(axis=(0, 1), keepdims=True)/max(_power(r), 1e-24)
    change = r*(ratio-center)
    a, b = (change[i::2].mean(0) for i in (0, 1))
    return np.array([_power(change)/max(_power(p), 1e-24), _cos(a, b),
                     _cos(a, np.roll(b, len(b)//2, 0))])


def _signal(x, scale):
    med = np.median(x, axis=0)
    rms = np.sqrt(np.mean(med**2, axis=0))
    t, last = np.tanh(med/scale), np.tanh(rms/scale)
    return np.array([_power(x)/len(x), _power(med), _power(t), _power(last),
                     np.mean(abs(t) >= .95), np.mean(last >= .95),
                     _cos(x, np.roll(x, 1, axis=0)),
                     _cos(x[::2].mean(0), x[1::2].mean(0))])


def _segment(x, ps, es):
    z = _al_interpolate(x, _al_offsets(x))
    _, p, e, q, f = _ao_predict(z)
    y = np.diff(z, axis=1)[:, :, 6:]
    if not np.allclose(y, p+e, atol=2e-12, rtol=0):
        raise ValueError("AO prediction and residual do not reconstruct the target")
    _, bp, be, _, _ = _ao_predict(x)
    weak = np.mean(y*y, axis=(0, 1)) < .005**2
    den = max(_power(e), 1e-24)
    return z, np.r_[_timing(p, e), _timing(p, e, True), _timing(bp, be),
                    _span(z, p, e), _shape(p), _power(e[:, [0, -1]])/den,
                    weak.mean(), _power(e[:, :, weak])/den, _cos(p, q),
                    _power(f)/den, _power(e)/max(_power(y), 1e-24),
                    *[_signal(v, s) for v, s in ((p, ps), (e, es), (q, ps), (f, es))]]


TIMING = ('gain', 'common', 'relative', 'other')
SIGNAL = ('mean_beat_mv2', 'median_mv2', 'time_tanh2', 'last_tanh2',
          'time_saturation', 'last_saturation', 'next_cos', 'split_cos')
FIELDS = (*(k+t for k in ('', 'inside_', 'before_') for t in TIMING),
          'ls_E', 'ls_slope_E', 'ls_Y', 'ratio_change', 'ratio_cos', 'ratio_shift',
          'edge_E', 'weak', 'weak_E', 'shift_P_cos', 'shift_E_factor', 'E_Y',
          *(k+'_'+t for k in ('P', 'E', 'shiftP', 'shiftE') for t in SIGNAL),
          'beats', 'noise', 'drift')


def _part(ids):
    waves = observe.raw_data()
    rows = np.zeros((len(ids), 2, len(FIELDS)))
    codes = np.zeros((len(ids), 3, 336))
    with threadpool_limits(1):
        for i, key in enumerate(ids):
            q, r, _, row = _windows(waves[key])
            rows[i, :, -3] = len(q)
            if len(q) < 5:
                continue
            blocks = [_segment(q, .05, .01), _segment(r, .02, .005)]
            for j, (_, values) in enumerate(blocks):
                rows[i, j, :-3] = values
                rows[i, j, -2:] = row['noise'], row['drift']
            codes[i] = _ao_products(*(z for z, _ in blocks))
    return ids, rows, codes


def _describe(a):
    if not len(a):
        return dict(n=0)
    return dict(n=len(a), median=np.median(a, axis=0).tolist())


def _groups(labels):
    mi, s, cd, h = labels[:, 1:].T
    yield 'S', 2, s & mi, ~s & mi
    yield 'H', 4, h & ~s, ~h & ~s
    for b in (0, 1):
        for c in (0, 1):
            yield f'H{b}{c}', 4, h & ~s & (mi == b) & (cd == c), ~h & ~s


def _matches(y, fold, rows):
    folds = []
    for i in FOLDS:
        test = fold == i
        m = nested.t_matrix((i,), fold)[:, :583]
        x = m[test]/np.where((sd := m[~test].std(0)) > 1e-10, sd, 1.)
        labels, z = y[test].astype(bool), rows[test]
        entry = {}
        for name, j, pos, neg in _groups(labels):
            part = dict(positive=_describe(z[pos & (z[:, 0, -3] >= 5)]))
            entry[name] = part
            if name not in ('H', 'S'):
                continue
            raw = np.stack([_arm(k, i)[0][:, j] for k in ('AObase','AO','AOq','AOr','AOshift','AOsort')])
            tri = np.asarray(list(_triples(raw, pos, neg, labels, x)))
            keep = tri[(z[tri, 0, -3] >= 10).all(1)]
            a, b, c = z[keep.T]
            wrong, right = abs(a-b), abs(a-c)
            part.update(matched=len(tri), used=len(keep), distinct=len(np.unique(keep)),
                        medians=np.median(z[keep], axis=0).tolist(),
                        closer_wrong=(wrong < right).sum(0).tolist(),
                        closer_right=(wrong > right).sum(0).tolist(),
                        gaps=np.median(abs(raw[0, keep[:, :1]]-raw[0, keep[:, 1:]]), axis=0).tolist())
        folds.append(entry)
    return folds


def audit():
    innovation.locked()
    observe.verify_raw()
    y, fold = observe.index()
    ref = innovation_design.load((0,), fold)
    rows = np.empty((len(fold), 2, len(FIELDS)))
    error = 0.
    with ProcessPoolExecutor(max_workers=5) as pool:
        for ids, chunk, code in pool.map(_part, np.array_split(np.arange(len(fold)), 100)):
            rows[ids] = chunk
            for j, name in enumerate(('AO','AOshift','AOsort')):
                error = max(error, float(np.max(abs(code[:, j]-ref[name][ids, 336:]))))
    good = rows[:, 0, -3] >= 5
    if (error >= 2e-10 or not np.isfinite(rows).all()
            or not np.array_equal(rows[:, 0, -3], innovation_design.diagnostics(fold)[:, 0, 0, 0])):
        raise ValueError("AO waveform replay or support drift")
    result = dict(fields=FIELDS, max_abs_error=error, all_supported=_describe(rows[good]),
                  signal_sum=rows[good, :, 24:56].sum(0).tolist(),
                  folds=_matches(y, fold, rows))
    return result


if __name__ == '__main__':
    with threadpool_limits(1):
        publish('ao_wave', audit())
