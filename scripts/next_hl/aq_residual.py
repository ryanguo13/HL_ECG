"""Audit old AO residuals on grouped fit. No features enter a classifier."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from policies.candidates.next_al.features import _al_interpolate, _al_offsets
from policies.candidates.next_ao.features import _ao_predict, _ao_products
from . import allocation, innovation, innovation_design, observe, passage
from .af_threshold import _arm
from .ak_beats import _windows
from .an_local import _triples
from .ao_wave import _cos, _groups, _power, _unit
from .c_cube import publish
from .split import FOLDS

FIELDS = ("beats", "noise", "p_rms", "p_travel", "target_travel", "gain", "common",
          "relative", "left", "before_gain", "before_common", "before_relative", "before_left",
          "before_after_cos", "median_gap", "gain_cos", "relative_cos", "error_cos", "left_cos",
          "shift_cos", "inner_cos", "multi_fraction", "offdiag_cos", "scrambled_cos",
          "left_mv", "even_odd_ratio", "lead_max")
ARMS = ("AQbase", "AO", "AP", "AQ")


def _resolve(p, e):
    """Project a strip, or a stack with shared coefficients, without crossing beat edges."""
    axes = tuple(range(e.ndim-1))
    def proj(d, v):
        return d * np.sum(d*v, axis=axes, keepdims=True)
    a = _unit(p, axes)
    gain = proj(a, e)
    t = np.gradient(p, axis=-2)
    t -= proj(a, t)
    u, v = _unit(t, axes), _unit(t, None)
    common = v*np.sum(v*e)
    differential = proj(u, e)-common
    left = e-gain-common-differential
    pieces = (gain, common, differential, left)
    den = _power(e)
    if abs(sum(map(_power, pieces))-den) > 1e-10*max(1., den):
        raise ValueError("Inconsistent AO energy partition")
    return pieces, np.array(list(map(_power, pieces)))/max(den, 1e-24)


def _offdiag(x):
    v = x.T @ x
    return v[np.triu_indices(6, 1)]


def _replay(x):
    z = _al_interpolate(x, _al_offsets(x))
    _, p, e, _, _ = _ao_predict(z)
    if not np.allclose(p+e, np.diff(z[:, :, 6:], axis=1), atol=2e-12, rtol=0):
        raise ValueError("AO reconstruction changed")
    return z, p, e


def _half(x):
    _, p, e = _replay(x)
    pm, em = np.median(p, 0), np.median(e, 0)
    (g, _, t, v), _ = _resolve(pm, em)
    return g, t, em, v


def _strip(x, noise):
    z, p, e = _replay(x)
    pm, em = np.median(p, 0), np.median(e, 0)
    (_, _, _, v), after = _resolve(pm, em)
    stack, before = _resolve(p, e)
    # A median need not commute with subtraction or the tangent projection.
    gap = np.median(p+e, 0)-pm-em
    a, b = (_half(x[k::2]) for k in (0, 1))
    u, w = a[-1], b[-1]
    scramble = np.column_stack([np.roll(w[:, j], j) for j in range(6)])
    energy = v*v
    top = np.max(energy, axis=1)
    den = max(_power(v), 1e-24)
    fields = np.r_[len(x), noise, np.sqrt(np.mean(pm**2)), abs(pm).sum(),
                   abs(np.median(p+e, 0)).sum(), after, before,
                   _cos(np.median(stack[-1], 0), v), _power(gap)/max(_power(em), 1e-24),
                   [_cos(l, r) for l, r in zip(a, b, strict=True)],
                   _cos(u, np.roll(w, len(w)//2, 0)), _cos(u[1:-1], w[1:-1]),
                   1-top.sum()/den if _power(v) else 0.,
                   _cos(_offdiag(u), _offdiag(w)), _cos(_offdiag(u), _offdiag(scramble)),
                   np.sqrt(np.mean(energy)), min(_power(u), _power(w))/max(_power(u), _power(w), 1e-24),
                   energy.sum(0).max()/den]
    return z, fields


def _part(ids):
    wave = observe.raw_data()
    with threadpool_limits(1):
        rows, codes = [], []
        for i in ids:
            q, r, _, stats = _windows(wave[i])
            blocks = [_strip(x, stats["noise"]) for x in (q, r)]
            rows.append([b for _, b in blocks])
            codes.append(_ao_products(*(z for z, _ in blocks))[0])
        return ids, np.array(rows), np.array(codes)


def _describe(a):
    return dict(n=len(a), median=np.median(a, 0).tolist() if len(a) else None)


def _balanced(x, tri, u, v):
    # Require all three endpoints to be similar, not just the two negatives.
    spread = np.ptp(x[tri], axis=1).max(1)
    return {str(limit): dict(n=int(mask.sum()), distinct=len(np.unique(tri[mask])),
                             nearer_wrong=(u[mask] < v[mask]).sum(0).tolist(),
                             nearer_right=(v[mask] < u[mask]).sum(0).tolist())
            for limit in (.5, 1.) for mask in (spread <= limit,)}


def _match(y, fold, rows, good):
    out = []
    for i in FOLDS:
        test = fold == i
        labels, z, ok = y[test].astype(bool), rows[test], good[test]
        entry = {}
        for name, j, pos, neg in _groups(labels):
            if name not in ("S", "H", "H01"):
                continue
            raw = np.stack([_arm(k, i)[0][:, j] for k in ARMS])
            p, n = pos & ok, neg & ok
            delta = raw[:, p, None]-raw[:, None, n]
            lost = (delta[0] < 0) & (delta[1] > 0) & (delta[2] < 0) & (delta[3] < 0)
            item = entry[name] = dict(positive=_describe(z[p]), lost=int(lost.sum()),
                                      lost_positive=_describe(z[p][lost.any(1)]),
                                      lost_negative=_describe(z[n][lost.any(0)]), strips=[])
            for block in z.transpose(1, 0, 2):
                # Scale nuisance distances once on the outer training subset.
                train = rows[~test & good, len(item["strips"]), :5]
                scale = train.std(0)
                x = block[:, :5]/np.where(scale > 1e-12, scale, 1.)
                tri = np.asarray(list(_triples(raw, p, n, labels, x)), dtype=int).reshape(-1, 3)
                left, wrong, right = block[tri.T]
                u, v = abs(left-wrong), abs(left-right)
                item["strips"].append(dict(
                    triples=len(tri), distinct=len(np.unique(tri)), medians=_describe(block[tri]),
                    balanced=_balanced(x, tri, u, v),
                    nearer_wrong=(u < v).sum(0).tolist(), nearer_right=(v < u).sum(0).tolist(),
                    abs_gap=_describe(abs(raw[0, tri[:, :1]]-raw[0, tri[:, 1:]])),
                    imbalance=_describe(abs(x[tri[:, 1]]-x[tri[:, 2]]))))
        out.append(entry)
    return out


def audit():
    innovation.locked()
    allocation.locked()
    passage.locked()
    observe.verify_raw()
    y, fold = observe.index()
    count = innovation_design.diagnostics(fold)[:, 0, 0, 0]
    good = count >= 10
    ref = innovation_design.load((0,), fold)["AO"][:, 336:]
    rows = np.zeros((len(fold), 2, len(FIELDS)))
    error = 0.
    with ProcessPoolExecutor(max_workers=4) as pool:
        for ids, part, codes in pool.map(_part, np.array_split(np.flatnonzero(good), 100)):
            rows[ids] = part
            error = max(error, float(np.max(abs(codes-ref[ids]))))
    if (error >= 2e-10 or not np.isfinite(rows).all()
            or not np.array_equal(rows[good, 0, 0], count[good])):
        raise ValueError("AO replay drift")
    return dict(fields=FIELDS, arms=ARMS, max_abs_error=error, supported=_describe(rows[good]),
                folds=_match(y, fold, rows, good),
                scope="Grouped fit only, >=10 beats. Half strips re-register and predict independently. "
                      "Strict reversal intersection only for endpoint descriptions. "
                      "Triples require four strict agreements, same negative labels, 12 nearest gaps per side. "
                      "Five nuisance variables use outer training SD, separately per strip.")


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("aq_residual", audit())
