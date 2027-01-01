"""Hold the MI-positive endpoint and initial signed margin band fixed across negative types."""

import numpy as np
from threadpoolctl import threadpool_limits

from . import constraint_pairs, enrichment, observe, subspace, subspace_fit as fit, subspace_solver as solver
from .c_cube import publish
from .split import FOLDS

ARMS = ("AAmi0", "AA", "AAperm")
GROUPS = ("norm", "hyp", "rest")
PARTS = ("shape", "first", "second", "bounded", "full", "C", "symmetric", "antisymmetric", "loop")
FIELDS = (*PARTS, "margin", "aa_delta", "perm_delta", "aa_vs_perm", "positive_delta", "negative_delta",
          "off_loss", "aa_loss", "perm_loss")


def _parts(x, w):
    if x.shape[1] != 3350 or w.shape != (3350,) or np.any(w[2303:2711]) or np.any(w[3062:]):
        raise ValueError("Expected AAmi0 MI columns")
    bounds = (0, 583, 967, 1351, 1895, 2303, 2711, 2804)
    terms = [x[:, a:b] @ w[a:b] for a, b in zip(bounds, bounds[1:]) if a != 2303]
    # Split the existing 16-phase linear score by reversal parity, without fitting a new score.
    h = x[:, 2804:2996]
    reflected = w[2804:2996].reshape(16, 12)[::-1].ravel()
    same, reverse = h @ w[2804:2996], h @ reflected
    return np.column_stack((*terms, (same + reverse) / 2, (same - reverse) / 2, x[:, 2996:3062] @ w[2996:3062]))


def _bins(margin):
    # Split on sign, including ties as a separate stratum. Include the endpoints.
    return np.sign(margin) * np.ceil(np.abs(margin) / .005)


def _pool(y, scores, parts, *, multiple=False):
    norm, mi, _, _, hyp = y.T
    pure = y.sum(1) == 1
    pool = [np.flatnonzero(m) for m in (norm & pure, ~norm & ~mi & hyp, ~norm & ~mi & ~hyp)]
    pos = np.flatnonzero(mi & (y[:, 2:].any(1) if multiple else pure))
    diff = scores[:, 1] - scores[:, 2]
    rows, pairs, used = [], np.zeros(3, dtype=int), np.zeros_like(y[:, 0], dtype=bool)
    nstrata = 0
    for p in pos:
        start = scores[p, 0] - scores[:, 0]
        bands = _bins(start)
        near = [ids[np.abs(start[ids]) <= .02] for ids in pool]
        common = set.intersection(*(set(bands[g]) for g in near))
        if not common:
            continue
        used[p] = True
        strata = []
        for key in sorted(common):
            groups = []
            for j, g in enumerate(near):
                n = g[bands[g] == key]
                pairs[j] += len(n)
                used[n] = True
                gap = scores[p] - scores[n]
                loss = (gap < 0) + .5 * (gap == 0)
                groups.append(np.r_[parts[p] - parts[n].mean(0), gap[:, 0].mean(),
                                    (gap[:, 1:] - gap[:, :1]).mean(0), (gap[:, 1] - gap[:, 2]).mean(),
                                    diff[p], diff[n].mean(), loss.mean(0)])
            strata.append(groups)
        rows.append(np.mean(strata, axis=0))
        nstrata += len(strata)
    if not rows:
        raise ValueError("No common support")
    return dict(eligible=len(pos), matched=len(rows), strata=nstrata, pairs=pairs.tolist(),
                unique_negative=[int(used[g].sum()) for g in pool], means=np.mean(rows, axis=0).round(11).tolist())


def summary(rows):
    if [r["outer"] for r in rows] != list(FOLDS):
        raise ValueError("Incomplete matched folds")
    means = np.array([r["means"] for r in rows])
    if means.shape != (5, 3, len(FIELDS)) or not np.isfinite(means).all():
        raise ValueError("Malformed panel")
    t = dict(zip(FIELDS, means.transpose(2, 0, 1), strict=True))
    for a, b in ((sum(t[k] for k in PARTS), t["margin"]), (t["aa_delta"] - t["perm_delta"], t["aa_vs_perm"]),
                 (t["positive_delta"] - t["negative_delta"], t["aa_vs_perm"]),
                 (t["positive_delta"], t["positive_delta"][:, :1] + np.zeros((1, 3)))):
        np.testing.assert_allclose(a, b, atol=6e-11, rtol=0)
    for r in rows:
        if (not 0 < r["matched"] <= r["eligible"] or r["strata"] < r["matched"]
                or len(r["pairs"]) != 3 or len(r["unique_negative"]) != 3
                or any(not 0 < u <= n or n < r["strata"] for u, n in
                       zip(r["unique_negative"], r["pairs"], strict=True))):
            raise ValueError("Invalid matched support")
    if (np.any(np.abs(t["margin"]) > .02) or np.any(np.ptp(t["margin"], axis=1) > .005)
            or np.any(np.ptp(t["off_loss"], axis=1) != 0)
            or np.any((means[:, :, -3:] < 0) | (means[:, :, -3:] > 1))):
        raise ValueError("Invalid signed bands or ranking loss")
    return dict(mean=means.mean(0).round(11).tolist(), **{
        k: np.sum([r[k] for r in rows], axis=0).tolist()
        for k in ("eligible", "matched", "strata", "pairs", "unique_negative")})


def audit():
    y, fold, h = fit.history._inputs()
    enrichment.locked()
    locked = subspace.locked()
    panels = {"only": [], "multiple": []}
    for i in FOLDS:
        held = (i,)
        valid = fold == i
        ids = observe.training_indices(fold, held)
        t, f, z, _ = fit._features(held, fold)
        stamp = fit._digest(ids, y, fold, t, f, z, h, np.asarray(solver.GRID))
        heads, _, _, stored = fit._load(held, stamp)
        raw, _ = constraint_pairs._load(ARMS, i, y[valid].shape, locked)
        for j, name in enumerate(ARMS):
            if tuple(locked[name][i]["chosen"]) != (10., 10.) or not np.array_equal(
                    raw[j], stored[i][name][solver.REF]):
                raise ValueError("Expected matching registered grid")
        x = np.column_stack([a[valid] for a in (t, f, z, h)])
        w, b = heads["AAmi0"]
        parts = _parts(x, w[solver.REF, :, 1])
        error = float(np.max(np.abs(parts.sum(1) + b[solver.REF, 1] - raw[0, :, 1])))
        if not error < 2e-10:
            raise ValueError("AAmi0 reconstruction failed")
        for key, rows in panels.items():
            measurements = _pool(y[valid].astype(bool), raw[:, :, 1].T, parts, multiple=key == "multiple")
            rows.append(dict(outer=i, error=error, **measurements))
    return dict(arms=list(ARMS), groups=list(GROUPS), fields=list(FIELDS), folds=panels,
                summary={key: summary(rows) for key, rows in panels.items()})


if __name__ == "__main__":
    with threadpool_limits(1):
        publish("aa_matched", audit())
