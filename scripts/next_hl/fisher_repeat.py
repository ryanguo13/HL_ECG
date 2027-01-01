"""Exploratory repeatability of matched fit errors. Never fits a predictor."""

import numpy as np
from threadpoolctl import threadpool_limits

from harness.metrics import SUPERCLASS_NAMES
from . import constraint, constraint_pairs, nested, observe
from .c_cube import publish
from .metrics import _groups
from .split import FOLDS


def windows(anchors):
    """Map F3 anchors to F1's 50,55,...,4945 grid. Keep only complete windows."""
    if anchors is None:
        return np.empty((0, 40), dtype=int)
    start = (np.asarray(anchors) - 50 + 2) // 5 - 8
    stop = np.minimum(np.r_[start[1:], 980], 980)
    valid = (start >= 0) & (start + 40 <= stop)
    return start[valid, None] + np.arange(40)


def halves(inf, wave, d):
    slots = windows(inf._f3_anchors(wave.astype(float))[1])
    if len(slots) < 5:
        return None
    desc = inf.sample_descriptors(wave, inf.CENTERS[slots.ravel()])
    z = inf.whiten(desc, d["pca_mean"], d["pca_whitening"])
    mu, var = d["gmm_means"], d["gmm_vars"]
    q = inf.posterior(z, d["gmm_priors"], mu, var)
    a = np.sqrt(q[:, :, None] / var) * (z[:, None, :] - mu)
    a = a.reshape(len(slots), 40, -1)
    # Split before averaging. Remove the phase-invariant part in each half.
    h = np.stack((a[::2].mean(0), a[1::2].mean(0)))
    return h - h.mean(1, keepdims=True)


def similarity(first, second):
    """Repeatability of a difference, with the same values moved by 200 ms."""
    a, b = first - second
    total = np.sum(a*a + b*b)
    if total <= 1e-24:
        return None
    return [float(2 * np.sum(a * np.roll(b, offset, axis=0)) / total) for offset in (0, 20)]


def matches(group, truth, raw, prob, code):
    """One joint FN, its nearest strict common inversion and nearest joint TP."""
    tp = group & truth & (prob > .5).all(0)
    fn = group & truth & (prob <= .5).all(0)
    for i in np.flatnonzero(fn):
        neg = group & ~truth & (raw > raw[:, i:i+1]).all(0)
        if not neg.any() or not tp.any():
            yield None
            continue
        def closest(mask):
            candidates = np.flatnonzero(mask)
            return int(candidates[np.argmin(np.square(code[candidates] - code[i]).sum(1))])
        yield (int(i), closest(neg), closest(tp))


def summarize(rows):
    n = len(rows)
    matched = [r for r in rows if r is not None]
    supported = [r for r in matched if all(x is not None for x in r)]
    out = dict(common_fn=n, matched=len(matched), complete=len(supported))
    if supported:
        for key, values in zip(("inverted_negative", "correct_positive"), zip(*supported), strict=True):
            a, b = np.asarray(values).T
            out[key] = dict(aligned=float(np.median(a)), shifted=float(np.median(b)),
                            positive=int((a > 0).sum()), better=int((a > b).sum()))
    return out


def review():
    nested.verify_inputs()
    observe.verify_raw()
    locked = constraint.published()["folds"]
    y, fold = observe.index()
    dictionaries = observe.dictionaries()
    wave = observe.raw_data()
    totals = {k: [] for k in constraint.GROUPS}
    folds = []
    for outer in FOLDS:
        ids = np.flatnonzero(fold == outer)
        truth = y[ids].astype(bool)
        raw, prob = constraint_pairs._load(("J", "K"), outer, truth.shape, locked)
        code = nested.t_matrix((outer,), fold)[ids, 583:1351]
        d = dictionaries[str(outer)]
        with observe.package() as mod:
            cache = {}
            def profile(i):
                if i not in cache:
                    cache[i] = halves(mod.inference, wave[ids[i]], d)
                return cache[i]
            row = {}
            groups = _groups(truth)
            for key in totals:
                cls, mask = groups[key]
                j = SUPERCLASS_NAMES.index(cls)
                rows = []
                for triplet in matches(mask, truth[:, j], raw[:, :, j], prob[:, :, j], code):
                    if triplet is None:
                        rows.append(None)
                        continue
                    a, b, c = map(profile, triplet)
                    rows.append([None, None] if any(x is None for x in (a, b, c))
                                else [similarity(a, b), similarity(a, c)])
                totals[key].extend(rows)
                row[key] = summarize(rows)
            folds.append(row)
            print("Checked fit fold", outer, len(cache), "distinct profiles", flush=True)
    return dict(split="fit", folds=folds, pooled={k: summarize(v) for k, v in totals.items()})


if __name__ == "__main__":
    with threadpool_limits(1):
        results = review()
    print(results["pooled"])
    publish("fisher_repeat", results)
