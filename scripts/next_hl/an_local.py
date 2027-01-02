"""Descriptive audit of existing AL voltages. No new design matrix or classifier."""
import numpy as np
from threadpoolctl import threadpool_limits

from policies.candidates.next_al.features import _al_interpolate, _al_offsets
from . import nested, observe, transport
from .af_threshold import _arm
from .ak_beats import _windows
from .c_cube import publish
from .split import FOLDS


def _repeat(x):
    # Compare each chest lead's differences with the strongest 3-D span of the
    # OTHER leads. Keep I and II, discard 4 dependent limb leads.
    d = np.diff(x[:, :, [0, 1, 6, 7, 8, 9, 10, 11]], axis=1)
    a, b = (d[i::2].mean(0) for i in (0, 1))
    total = np.sum(a[:, 2:]**2)
    out = np.zeros(6)
    for j in range(2, 8):
        u, s, _ = np.linalg.svd(np.delete(a, j, axis=1), full_matrices=False)
        u = u[:, :min(3, np.count_nonzero(s > 1e-10))]
        e = a[:, j] - u @ (u.T @ a[:, j])
        f = b[:, j] - u @ (u.T @ b[:, j])
        out += [e@e, f@f, e@f, e@np.roll(f, len(f)//2),
                np.sum(d[:, :, j]**2)/len(d),
                np.sum(d[:, :, j]*np.roll(d[:, :, j], 1, axis=0))/len(d)]
    den = np.sqrt(out[0]*out[1])
    if min(total, den, out[4]) <= 1e-16:
        return None
    return np.array([out[0]/total, out[2]/den, out[3]/den, out[5]/out[4]])


def _sample(x):
    q, r, _, row = _windows(x)
    if len(q) < 10:
        return None
    vals = [_repeat(_al_interpolate(z, _al_offsets(z))) for z in (q, r)]
    if any(v is None for v in vals):
        return None
    return np.r_[*vals, row["noise"], row["drift"]]


def _triples(raw, pos, neg, labels, morph):
    for i in np.flatnonzero(pos):
        diff = raw[:, i, None] - raw
        near = []
        for side in (-1, 1):
            candidates = np.flatnonzero(neg & (side*diff > 0).all(0))
            take = candidates[np.argsort(abs(diff[0, candidates]), kind="stable")[:12]]
            near.append(take)
        a, b = near
        valid = (labels[a, None] == labels[b]).all(2)
        if not valid.any():
            continue
        # Match both endpoints to the same positive on old morphology.
        cost = sum(np.mean((morph[t]-morph[i])**2, axis=1).reshape(shape)
                   for t, shape in ((a, (-1, 1)), (b, (1, -1))))
        j, k = np.unravel_index(np.argmin(np.where(valid, cost, np.inf)), valid.shape)
        yield i, a[j], b[k]


def audit():
    transport.locked()
    observe.verify_raw()
    y, fold = observe.index()
    waves, rows = observe.raw_data(), []
    for i in FOLDS:
        test = fold == i
        m = nested.t_matrix((i,), fold)[:, :583]
        x = m[test] / np.where((sd := m[~test].std(0)) > 1e-10, sd, 1.)
        labels = y[test].astype(bool)
        mi, s, h = labels[:, [1, 2, 4]].T
        cache, row = {}, {}
        for name, j, pos, neg in (("H", 4, h & ~s, ~h & ~s), ("S", 2, s & mi, ~s & mi)):
            raw = np.stack([_arm(k, i)[0][:, j] for k in ("ANbase", "AN", "ANq", "ANturn", "ANflat")])
            triples = list(_triples(raw, pos, neg, labels, x))
            for k in sorted({v for t in triples for v in t} - cache.keys()):
                cache[k] = _sample(waves[np.flatnonzero(test)[k]])
            use = [t for t in triples if all(cache[k] is not None for k in t)]
            z = np.array([[cache[k] for k in t] for t in use])
            row[name] = dict(matched=len(triples), available=len(use),
                             distinct=len({k for t in use for k in t}),
                             medians=np.median(z, axis=0).tolist(),
                             nearer_error=np.sum(abs(z[:, 0]-z[:, 1]) < abs(z[:, 0]-z[:, 2]), 0).tolist(),
                             gaps=np.median([abs(raw[0, a]-raw[0, [b,c]]) for a,b,c in use],0).tolist())
        rows.append(row)
    return dict(folds=rows, units="Grouped fit. Triples positive, wrong negative, correct negative. "
                "Q then R: unexplained first-half difference energy share, split correlation, "
                "half-cycle phase shift, next-beat agreement. Then noise and drift in mV. "
                "Nearer_error counts strict smaller absolute gaps to the wrong negative.")


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("an_local", audit())
