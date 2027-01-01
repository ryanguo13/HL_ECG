"""Resolve the already scored AC cross term on the original grouped-fit holdouts."""

from itertools import combinations

import numpy as np
from threadpoolctl import threadpool_limits

from . import cross, cross_cases, cross_design, cross_fit, k_cases, observe, p_shards
from .c_cube import publish
from .energy_paths import paths
from .order_ledger import _read
from .split import FOLDS

PAIRS = np.array([(i, j) for i, j in combinations(range(16), 2) if i//4 == j//4]).T
GROUPS = ("MI", "MI_only", "MI_norm", cross_cases.HYP_NEG, cross_cases.OTHER_REST)
TERMS = ("mean_ge1", "centered_ge1", "mean_lt1", "centered_lt1")
TOL = 2e-10


def decompose(q, u, prior, w):
    """Keep AC's nonlinear gain evaluated at the original total. Return scalars only."""
    if (q.shape != (len(q), 24) or u.shape != (len(q), 24, 16) or prior.shape != (24,)
            or w.shape != (576,) or not len(q) or (prior <= 0).any() or (q < 0).any()
            or not np.allclose(q.sum(1), 1, atol=1e-12, rtol=0)):
        raise ValueError("Invalid posterior, residual, prior or coefficient")
    n = len(q)
    mass = q.sum(0)
    # Divide after scaling by the largest weight, even for subnormal support.
    peak = q.max(0)
    weights = np.divide(q, peak, out=np.zeros_like(q), where=peak > 0)
    mu = np.einsum("tk,tkj->kj", weights, u) / np.maximum(1., weights.sum(0))[:, None]
    i, j = PAIRS
    a = mass[:, None] / n * mu[:, i] * mu[:, j]
    root = np.sqrt(q)[..., None]

    def gram(v):
        x = (v * root).transpose(1, 0, 2)
        return (x.transpose(0, 2, 1) @ x)[:, i, j] / n

    b, total = gram(u - mu), gram(u)
    error = float(abs(a + b - total).max())
    x = total / np.sqrt(prior[:, None])
    gain = 1 / (np.sqrt(prior[:, None]) * np.sqrt(abs(x) + 1/980))
    gain /= np.sqrt(2.) * max(1e-12, np.linalg.norm(total * gain))
    actual = total * gain
    weight = gain * w.reshape(24, 24)
    scores = np.array([(block * weight)[keep].sum() for keep in (mass >= 1, mass < 1)
                       for block in (a, b)])
    if not error < TOL or not abs(scores.sum() - actual.ravel() @ w) < TOL:
        raise ValueError("AC raw or scored decomposition failed")
    stats = np.array([(mass == 0).sum(), (mass < 1e-12).sum(), (mass < 1).sum(),
                      np.square(actual[mass < 1]).sum(), np.square(actual).sum(),
                      abs(a).sum(), abs(b).sum(), abs(total).sum()])
    return actual.ravel(), scores, stats, error


def _record(inf, wave, mask, d, w):
    ticks = np.flatnonzero(mask).reshape(-1, 40)[:, :16].ravel()
    if len(ticks) < 80 or mask.all():
        return np.zeros(576), np.zeros(4), np.zeros(8), 0.
    desc = inf.sample_descriptors(wave, inf.CENTERS[ticks])
    z = inf.whiten(desc, d["pca_mean"], d["pca_whitening"])
    prior, mu, var = (d[k] for k in ("gmm_priors", "gmm_means", "gmm_vars"))
    q = inf.posterior(z, prior, mu, var)
    return decompose(q, (z[:, None] - mu) / np.sqrt(var), prior, w)


def margins(y, start, end, scores):
    """Per-pair signed contributions. A tie splits between both half-layers."""
    p, n = np.flatnonzero(y), np.flatnonzero(~y)
    delta = scores.sum(1)
    terms = (end - start - delta, scores[:, 0] + scores[:, 2], scores[:, 1] + scores[:, 3])
    auc, change = paths(y, start, end, terms)
    before = start[p, None] - start[n]
    after = end[p, None] - end[n]
    gain2 = (np.sign(after) - np.sign(before)).astype(np.int8)
    groups = dict(fixed=np.maximum(gain2, 0), introduced=np.maximum(-gain2, 0),
                  near=2 * (np.abs(before) <= .02))
    summary = {}
    for name, weight in groups.items():
        count = int(weight.sum())
        if not count:
            raise ValueError("Missing margin stratum")
        means = (weight.sum(1) @ scores[p] - weight.sum(0) @ scores[n]) / count
        summary[name] = dict(count=count / 2, margin=means.tolist())
    return dict(pairs=len(p)*len(n), auc=auc.tolist(), paths=change.tolist(), **summary)


def audit():
    locks = cross.locked()
    y, fold, h = cross_fit._inputs()
    public = _read("cross_cases")["groups"]
    raw, dictionaries = observe.raw_data(), observe.dictionaries()
    rows = []
    for i in FOLDS:
        strips = p_shards.read((i,), fold, outer_only=True)
        ids, codes = cross_design.read((i,), fold, outer_only=True)
        t, f, z, missing = cross_fit.aa._features((i,), fold)
        if (not np.array_equal(ids, strips.ids)
                or not np.array_equal(missing[ids], (strips.ticks < 200) | (strips.ticks == 980))):
            raise ValueError("AC offsets or support disagree")
        models = {}
        for arm in ("AC", "ACdiag"):
            x = np.column_stack((t[ids], f[ids], z[ids], codes[arm]))
            models[arm] = k_cases._read(arm, i, x, h[ids], locks[arm][i])
        w = models["AC"]["coef"][3095:-639, 1]
        parts = np.zeros((len(ids), 4))
        stats = np.zeros(8)
        err_code = err_raw = 0.
        with observe.package() as pkg:
            for j, idx in enumerate(ids):
                c, parts[j], values, err = _record(pkg.inference, raw[idx], strips.mask[j],
                                                   dictionaries[str(i)], w)
                stats += values
                err_code = max(err_code, float(abs(c - codes["ACcross"][j]).max()))
                err_raw = max(err_raw, err)
        err_score = float(abs(parts.sum(1) - codes["ACcross"] @ w).max())
        if not max(err_raw, err_score, err_code) < TOL or parts[missing[ids]].any():
            raise ValueError("AC holdout mismatch")
        labels = y[ids].astype(bool)
        masks = cross_cases._masks(labels)
        groups = {}
        for g in GROUPS:
            keep = masks[g][1]
            group = margins(labels[keep, 1], models["ACdiag"]["scores"][keep, 1],
                            models["AC"]["scores"][keep, 1], parts[keep])
            ref = public[g]["folds"][i]
            want = [1 - ref["arms"][k]["loss"]/ref["pairs"] for k in ("ACdiag", "AC")]
            if group["pairs"] != ref["pairs"] or not np.allclose(group["auc"], want, atol=2e-15, rtol=0):
                raise ValueError("Changed AC rank endpoints")
            groups[g] = group
        rows.append(dict(outer=i, records=len(ids), support=int((~missing[ids]).sum()),
                         errors=dict(raw=err_raw, code=err_code, score=err_score),
                         totals=stats.tolist(), rms=np.sqrt(np.mean(parts**2, axis=0)).tolist(),
                         groups=groups))
        print(i, rows[-1]["errors"], flush=True)
    return dict(terms=list(TERMS), path_terms=["other", "mean_product", "centered"],
                total_fields=["zero", "below_1e-12", "below_one", "low_norm2", "norm2",
                              "absolute_mean_product", "absolute_centered", "absolute_total"],
                folds=rows)


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("ac_origin", audit())
