"""Reconstruct AIsame and AIsym on every old fit beat. Keep intermediates in memory."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from . import observe
from .alignment_verify import _beats, TOL
from .order_ledger import _read
from .split import FOLDS


STEPS = ("step", "gain", "median", "B")
SIDES = ("Q", "R")
CHECKS = ("lag", "energy", "gain", "median", "code", "sum")


def _donors(x):
    """Linear weights at this sample's coordinate medians, splitting tied ranks equally."""
    lo, hi = (len(x)-1)//2, len(x)//2
    ranks = np.partition(x, (lo, hi), axis=0)
    a = x == ranks[lo]
    w = a/a.sum(0)
    if lo != hi:
        b = x == ranks[hi]
        w = (w+b/b.sum(0))/2
    return w


def _block(y, x, stored, diag):
    """Follow the original median donors until the matched beats are re-pooled."""
    n = x.shape[1]
    c = (y-y.mean(1, keepdims=True))/np.sqrt(y.shape[1])
    d = np.diff(x, axis=1)
    w = c @ (x.swapaxes(1, 2) @ x/n)
    step = -(c @ d.swapaxes(1, 2)) @ d/(2*n)
    v = w+step
    # Independent lag form with half weight on the two endpoint self-products.
    edge = x[:, :-1].swapaxes(1, 2) @ x[:, 1:]
    ends = x[:, (0, -1)]
    lag = c @ ((edge+edge.swapaxes(1, 2)+ends.swapaxes(1, 2) @ ends)/(2*n))
    nw, nv = (np.linalg.norm(z, axis=(1, 2)) for z in (w, v))
    den = np.maximum(np.maximum(nv, nw/12), 1e-12)
    gain = nw/den
    matched = v*gain[:, None, None]
    energy = np.sum(matched**2, axis=(1, 2))
    if np.sum(den > nv) != diag[1]+diag[2] or diag[0] != len(y):
        raise ValueError("AIsym beat support or gain protection changed")
    m0, m1 = (np.median(z, axis=0) for z in (w, matched))
    a, b = _donors(w), _donors(matched)
    s0, s1 = (1/np.sqrt(2*np.sum(m*m)+1/72) for m in (m0, m1))
    code = np.stack((m0*s0, m1*s1)).reshape(2, -1)
    parts = np.stack([(a*step).sum(0)*s0, (a*(matched-v)).sum(0)*s0,
                      ((b-a)*matched).sum(0)*s0, m1*(s1-s0)]).reshape(4, -1)
    errors = [abs(v-lag).max(), abs(energy-(nw*nv/den)**2).max(),
              abs(np.array([nw @ nw, energy.sum(), gain.max()])-diag[[3, 5, 9]]).max(),
              max(abs((a*w).sum(0)-m0).max(), abs((b*matched).sum(0)-m1).max()),
              abs(code-stored).max(), abs(parts.sum(0)-(stored[1]-stored[0])).max()]
    if not np.all(np.array(errors) < TOL):
        raise ValueError(f"AIsym raw replay mismatch {errors}")
    return parts, errors, int(np.any(a != b, axis=0).sum())


def _chunk(job):
    ids, valid, stored, diag = job
    parts = np.zeros((len(ids), 4, 336))
    changed = np.zeros((len(ids), 2), np.int64)
    errors = np.zeros(len(CHECKS))
    with threadpool_limits(1):
        for j, wave in enumerate(observe.raw_data()[ids]):
            u, r, _ = _beats(wave)
            if bool(len(u)) != valid[j] or np.any(diag[j, :, 0] != len(u)):
                raise ValueError("I beat support changed")
            if not len(u):
                if stored[j].any():
                    raise ValueError("Nonzero I fallback")
                continue
            b = r/np.sqrt(1+np.sum(r*r, axis=2, keepdims=True))
            for k, (y, x, cols) in enumerate(((u, b, slice(192)), (b, u, slice(192, None)))):
                value, err, changed[j, k] = _block(y, x, stored[j, :, cols], diag[j, k])
                parts[j, :, cols] = value
                errors = np.maximum(errors, err)
    return ids, parts, changed, errors


def replay(fold, blocks, support, stats):
    """Inputs come from bend_design._read, which checks the raw and shard hashes."""
    reference = _read("bend_verify")["folds"]
    stored = np.stack([blocks[k] for k in ("AIsame", "AIsym")], axis=1)
    parts = np.empty((len(fold), 4, 336))
    changed = np.empty((len(fold), 2), np.int64)
    errors = np.zeros(len(CHECKS))
    seen = np.zeros(len(fold), bool)
    jobs = ((ids, support[ids], stored[ids], stats[ids]) for _, ids in observe.chunks(fold))
    with ProcessPoolExecutor(3) as pool:
        for j, (ids, data, count, err) in enumerate(pool.map(_chunk, jobs), 1):
            if seen[ids].any() or len(np.unique(ids)) != len(ids):
                raise ValueError("Duplicate AI replay")
            parts[ids], changed[ids], seen[ids] = data, count, True
            errors = np.maximum(errors, err)
            if j % 10 == 0:
                print("AIsym waveform shards", j, flush=True)
    if not seen.all() or parts[~support].any():
        raise ValueError("Incomplete AIsym replay")
    rows = []
    for i in FOLDS:
        keep = fold == i
        row = dict(support=int(support[keep].sum()), beats=int(stats[keep, 0, 0].sum()),
                   changed=changed[keep].sum(0).tolist())
        if (row["support"] != reference[i]["support"]
                or any(row["beats"] != reference[i]["energy"]["AIsym"][side]["beats"] for side in SIDES)):
            raise ValueError("Different AIsym fold support")
        rows.append(row)
    return parts, dict(steps=list(STEPS), sides=list(SIDES), folds=rows,
                       max_error=dict(zip(CHECKS, errors.tolist(), strict=True)))
