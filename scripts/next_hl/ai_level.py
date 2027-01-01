"""Audit temporal centering with existing AF inner products and AI grouped-fit errors."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.ndimage import uniform_filter1d
from threadpoolctl import threadpool_limits

from . import bend, bend_fit as fit, observe
from .alignment_verify import _beats, _detect
from .constraint_pairs import _load
from .c_cube import publish
from .split import FOLDS

ARMS = ("AIsame", "AI", "AIshift", "AIsym", "AC")
GROUPS = ("STTC_MI", "HYP_no_STTC")
CONTROLS = ("r_rms", "q_rms", "repeat", "baseline", "drift")
FIELDS = (*CONTROLS, "share", "dot_energy", "dot_total", "repeat_dot")


def _agreement(x):
    # Sum over all unordered pairs of 2*dot divided by pooled pair energy.
    energy = np.square(x).sum()
    return ((np.square(x.sum(0)).sum()-energy)/((len(x)-1)*energy)
            if len(x) > 1 and energy > 0 else np.nan)


def _measure(u, r, q, baseline):
    b = r/np.sqrt(1+np.square(r).sum(2, keepdims=True))
    d = u @ b.transpose(0, 2, 1) / np.sqrt(192.)  # AF's existing D, before median
    dc = d.mean(2)
    total = np.square(d).sum()
    level = 12*np.square(dc).sum()
    if abs(total-level-np.square(d-dc[..., None]).sum()) > 2e-10:
        raise ValueError("AF temporal decomposition")
    share = 12*np.square(b.mean(1)).sum()/max(np.square(b).sum(), 1e-15)
    rms = lambda x: np.sqrt(np.square(x).mean())
    base = np.median(baseline, axis=0)
    z = [rms(r), rms(q), _agreement(b), rms(base), rms(baseline-base), share,
         level, total, _agreement(dc)]
    return np.r_[z, np.median(b.mean(1), axis=0), np.median(dc, axis=0)]


def _shard(job):
    ids, expected = job
    rows = np.full((len(ids), len(FIELDS)+28), np.nan)
    count = np.zeros(len(ids), int)
    maximum = 0.
    with threadpool_limits(1):
        for j, wave in enumerate(observe.raw_data()[ids]):
            u, r, q = _beats(wave)
            count[j] = len(u)
            if not len(u):
                continue
            # Use all detected centers, independent of subsequent phase truncation.
            x = np.asarray(wave, float)
            ok, centers = _detect(x)
            trace = uniform_filter1d(np.where(ok[:, None], x, 0.), 3, axis=1)
            base = trace[:, centers[:, None]+np.arange(-55, -39)].mean(2).T
            rows[j] = _measure(u, r, q, base-np.median(trace, axis=1))
            observed = np.r_[np.median(r, 0).ravel(), np.median(q[:, None]*r, 0).ravel()]
            maximum = max(maximum, float(np.max(abs(observed-expected[j]))))
    return ids, count, rows, maximum


def _paired(pos, neg, labels, raw, controls):
    """One triplet per positive. Both negative pools have the same joint label."""
    chosen = []
    code = labels.astype(int) @ (1 << np.arange(5))
    for p in pos:
        margin = raw[p]-raw[neg]
        right = np.flatnonzero(np.all(margin > 0, axis=1))
        wrong = np.flatnonzero(np.all(margin < 0, axis=1))
        # Require both negatives to lie near the same starting score.
        right = right[margin[right, 0] <= .05]
        wrong = wrong[margin[wrong, 0] >= -.05]
        a, b = np.nonzero(code[neg[right], None] == code[neg[wrong]])
        win, loss = right[a], wrong[b]
        small, large = np.sort(np.array([margin[win, 0], -margin[loss, 0]]), axis=0)
        keep = large <= 2*small
        if not keep.any():
            continue
        i, j = neg[win[keep]], neg[loss[keep]]
        distance = lambda v, w: np.square(controls[v]-controls[w]).mean(axis=1)
        cost = distance(i, p)+distance(j, p)+distance(i, j)
        k = np.lexsort((j, i, large[keep], cost))[0]
        chosen.append((p, i[k], j[k]))
    return np.array(chosen, int).reshape(-1, 3)


def _compare(triples, values, raw, features):
    if not len(triples):
        return dict(n=0)
    p, a, b = triples.T
    out = dict(n=len(p), distinct_neg=int(len(np.unique([a, b]))),
               start=[float(np.mean(np.abs(raw[p, 0]-raw[x, 0]))) for x in (a, b)],
               controls={k: [float(np.mean(np.abs(values[p, i]-values[x, i])))
                             for x in (a, b)] for i, k in enumerate(CONTROLS)})
    out["distances"] = {}
    for key, matrix in features.items():
        d, e = (np.linalg.norm(matrix[p]-matrix[x], axis=1) for x in (a, b))
        out["distances"][key] = [float(d.mean()), float(e.mean()),
                                  float((e < d).sum()+.5*(e == d).sum())]
    return out


def _standard(x, train):
    std = x[train].std(0)
    return x/np.where(std > 1e-12, std, 1.)


def _fold(i, y, fold, h, blocks, values, locks):
    valid = fold == i
    t, f, _, _ = fit.aa._features((i,), fold)
    raw, _ = _load(ARMS, i, y[valid].shape, locks)
    ok = np.isfinite(values).all(1)
    training = ~valid & ok
    size = len(FIELDS)
    nuisance = _standard(values[:, :5], training)
    level = values[:, size:size+12]
    # Equal weight to the five nuisance measures jointly and the twelve mean leads jointly.
    matched = np.c_[nuisance/np.sqrt(5), _standard(level, training)/np.sqrt(12)]
    features = {"shape": _standard(t[:, :583], ~valid)[valid],
                "fisher": t[valid, 583:1351], "F": f[valid],
                "r": _standard(h[:, -288:-144], ~valid)[valid],
                "qr": _standard(h[:, -144:], ~valid)[valid],
                "AG_R": blocks["AIsame"][valid, 192:], "AI_R": blocks["AI"][valid, 192:],
                "mean_B": level[valid], "AF_D_mean": values[valid, -16:]}
    data, yy = values[valid], y[valid].astype(bool)
    out = {}
    for group, col, pool in zip(GROUPS, (2, 4), (yy[:, 1], ~yy[:, 2]), strict=True):
        scores = raw[:, :, col].T
        pos = np.flatnonzero(pool & yy[:, col] & ok[valid])
        neg = np.flatnonzero(pool & ~yy[:, col] & ok[valid])
        triples = _paired(pos, neg, yy, scores, matched[valid])
        high = data[triples[:, 0], 5] >= .75
        out[group] = dict(positive=len(pos), negative=len(neg))
        for name, mask in (("steady", high), ("other", ~high)):
            q = triples[mask]
            out[group][name] = _compare(q, data, scores, features)
            if len(q):
                p, a, b = q.T
                flip = lambda v: np.mean(data[v, -16:], axis=1) < 0
                out[group][name]["opposite"] = [int(np.sum(flip(p) != flip(v))) for v in (a, b)]
    return out


def run():
    y, fold, h = fit._inputs()
    locks = bend.locked()
    support = fit.design.support(fold)
    blocks = fit.design.load((0,), fold)
    count = np.zeros(len(y), int)
    values = np.full((len(y), len(FIELDS)+28), np.nan)
    seen = np.zeros(len(y), bool)
    with ProcessPoolExecutor(4) as pool:
        jobs = ((ids, h[ids, -288:]) for _, ids in observe.chunks(fold))
        for i, (ids, n, rows, maximum) in enumerate(pool.map(_shard, jobs), 1):
            if not maximum < 2e-10 or np.any(seen[ids]) or len(np.unique(ids)) != len(ids):
                raise ValueError("I response or order")
            seen[ids] = True
            count[ids], values[ids] = n, rows
            if i % 10 == 0:
                print("AI centering", i, flush=True)
    if (not seen.all() or not np.array_equal(count > 0, support) or count.sum() != 195714
            or np.any(h[~support, -288:])):
        raise ValueError("I beat count")
    data = {}
    for name, mask in (("all", support), ("steady", support & (values[:, 5] >= .75)),
                       ("other", support & (values[:, 5] < .75))):
        v = values[mask]
        data[name] = dict(n=len(v), beats=int(count[mask].sum()), repeat=int(np.isfinite(v[:, 8]).sum()),
                          share=float(v[:, 5].mean()), coherence=float(np.nanmean(v[:, 8])),
                          fraction=float(v[:, 6].sum()/v[:, 7].sum()))
    data["folds"] = [_fold(i, y, fold, h, blocks, values, locks) for i in FOLDS]
    publish("ai_level", data)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
