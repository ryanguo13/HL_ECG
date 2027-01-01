"""Grouped fit only. Compare the phase mean and the remaining AE variation."""

import numpy as np
from threadpoolctl import threadpool_limits

from harness.metrics import SUPERCLASS_NAMES as CLASSES
from . import observe, orientation, orientation_design as design, orientation_fit as fit
from .ab_margins import _orders
from .c_cube import publish
from .constraint_pairs import _load
from .fisher_neighbors import _scaled
from .order_ledger import _read
from .split import FOLDS


ARMS = ("AC", "AE", "AEsort", "AEpool")
TERMS = ("S_mean", "S_residual", "A_mean", "A_residual", "old")
VIEWS = ("shape", "r", "qr", *TERMS[:4], *("sort_" + k for k in TERMS[:4]))
GROUPS = {"STTC": "STTC", "STTC_MI": "STTC", "HYP": "HYP", "HYP_no_STTC": "HYP"}


def _split(x):
    """Orthogonal projection on the phase-constant subspace, after beat pooling."""
    a = x.reshape(len(x), 2, 12, 66)
    mean = a.mean(2, keepdims=True)
    return np.stack((np.broadcast_to(mean, a.shape), a - mean), axis=2).reshape(len(x), 4, -1)


def _triples(y, c, raw, valid):
    """For each positive use the closest AC bracket within one negative label cell."""
    code = y.astype(int) @ (1 << np.arange(y.shape[1]))
    groups = [np.flatnonzero((code == k) & valid) for k in np.unique(code[~y[:, c]])]
    found = []
    for p in np.flatnonzero(y[:, c] & valid):
        gap = raw[:, p, None] - raw
        good, bad = (gap > 0).all(0), (gap < 0).all(0)
        candidates = []
        for group in groups:
            a, b = group[good[group]], group[bad[group]]
            if a.size and b.size:
                i, j = a[gap[0, a].argmin()], b[gap[0, b].argmax()]
                x, z = gap[0, i], -gap[0, j]
                candidates.append((max(x, z), x + z, i, j))
        if candidates:
            found.append((p, *min(candidates)[2:]))
    return np.array(found, dtype=int).reshape(-1, 3)


def _distances(pair, shape, suffix, codes):
    p, n = pair
    norm = np.linalg.norm
    a = norm(shape[p]-shape[n], axis=1)
    b = norm((suffix[p]-suffix[n]).reshape(len(p), 2, 144), axis=2)
    return np.column_stack((a, b, *(norm(x[p]-x[n], axis=2) for x in codes)))


def _match(labels, c, raw, valid, shape, suffix, codes):
    p, i, j = _triples(labels, c, raw, valid).T
    gaps = np.array([raw[0, p]-raw[0, i], raw[0, j]-raw[0, p]])
    good, bad = [_distances((p, n), shape, suffix, codes) for n in (i, j)]
    out = {}
    for key, sel in (("all", np.ones(len(p), bool)), ("balanced", gaps.max(0) <= 2*gaps.min(0))):
        if not sel.any():
            raise ValueError("No matched controls")
        out[key] = dict(n=int(sel.sum()), negatives=[len(np.unique(n[sel])) for n in (i, j)],
                        gaps=gaps[:, sel].mean(1).round(10).tolist(),
                        correct=good[sel].mean(0).round(10).tolist(), wrong=bad[sel].mean(0).round(10).tolist(),
                        closer=(.5 + .5*np.sign(good[sel]-bad[sel]).mean(0)).round(10).tolist())
    return out


def _fold(i, y, fold, h, arms, support, locks):
    held, keep = (i,), fold == i
    ids = observe.training_indices(fold, held)
    t, f, z, missing = fit.aa._features(held, fold)
    base = fit._digest(ids, y, fold, t, f, z, h, np.asarray(fit.GRID))
    ac, _, _, old = fit._reference(held, fold, base, missing)
    heads, grid = fit._load(held, fit._signature(old, arms, missing, ~support))
    labels = y[keep].astype(bool)
    raw = _load(ARMS, i, labels.shape, locks)[0]
    shape = np.column_stack((_scaled(np.column_stack((t[:, :583], t[:, 1351:])), ids, keep),
                             _scaled(h[:, :351], ids, keep))) / np.sqrt(2.)
    codes, parts = [], []
    for a, name in enumerate(ARMS[1:3], 1):
        j = fit.GRID.index(tuple(locks[name][i]["chosen"]))
        w, b = (v[j] for v in heads[name])
        x = np.column_stack([v[keep] for v in (t, f, z, ac, arms[name], h)])
        for check in (grid[i][name][j], x @ w + b):
            np.testing.assert_allclose(check, raw[a], rtol=0, atol=2e-10)
        blocks = _split(arms[name][keep])
        codes.append(blocks)
        # Repeat S and A coefficients for the phase average and residual respectively.
        coef = np.repeat(w[-2223:-639].reshape(2, 792, 5), 2, axis=0)
        new = np.einsum("njk,jkc->njc", blocks, coef)
        old_change = x[:, :3671] @ w[:3671] + h[keep] @ w[-639:] + b - raw[0]
        parts.append(np.concatenate((new, old_change[:, None]), axis=1))
        np.testing.assert_allclose(parts[-1].sum(1), raw[a]-raw[0], rtol=0, atol=2e-10)
    panels = {}
    for key, target in GROUPS.items():
        c = CLASSES.index(target)
        use = {"STTC_MI": labels[:, CLASSES.index("MI")],
               "HYP_no_STTC": ~labels[:, CLASSES.index("STTC")]}.get(key, np.ones(len(labels), bool))
        truth, scores = labels[use, c], raw[:, use, c]
        n = int(truth.sum() * (~truth).sum())
        effects = {}
        for name, start, end, change in (("AE", 0, 1, parts[0]), ("AEsort", 0, 2, parts[1]),
                                          ("AE_vs_sort", 2, 1, parts[0]-parts[1])):
            gains = _orders(truth, scores[start], scores[end], change[use, :, c])
            effects[name] = (n*gains).round(7).tolist()
        matched = _match(labels[use], c, scores, (support[keep] & ~missing[keep])[use],
                         shape[use], h[keep, 351:][use], [x[use] for x in codes])
        panels[key] = dict(pairs=n, effects=effects, matched=matched)
    return dict(outer=i, groups=panels)


def check_public(report):
    old = _read("grouped_orientation")["folds"]
    if (report["split"] != "fit" or report["terms"] != list(TERMS) or report["views"] != list(VIEWS)
            or report["arms"] != list(ARMS)):
        raise ValueError("Changed AE audit layout")
    for i, row in zip(FOLDS, report["folds"], strict=True):
        if row["outer"] != i or row["groups"].keys() != GROUPS.keys():
            raise ValueError("Changed group or outer fold")
        for key, panel in row["groups"].items():
            base = [old[k][i]["classes" if key in CLASSES else "groups"][key] for k in ARMS]
            if panel["pairs"] != base[0]["pairs"]:
                raise ValueError("Different ranking denominator")
            for name, a, b in (("AE", 0, 1), ("AEsort", 0, 2), ("AE_vs_sort", 2, 1)):
                values = np.asarray(panel["effects"][name])
                if values.shape != (5,) or not abs(values.sum()-base[a]["loss"]+base[b]["loss"]) < 1e-6:
                    raise ValueError("Phase terms do not restore the ranking change")
            limit = base[0]["positive"]
            for k in ("all", "balanced"):
                m = panel["matched"][k]
                x = np.array([m["correct"], m["wrong"], m["closer"]])
                gaps = np.array(m["gaps"])
                if not (0 < m["n"] <= limit and len(m["negatives"]) == 2 and
                        all(0 < v <= min(m["n"], base[0]["negative"]) for v in m["negatives"])
                        and x.shape == (3, len(VIEWS)) and np.isfinite(x).all() and (x >= 0).all()
                        and (x[-1] <= 1).all() and gaps.shape == (2,) and np.isfinite(gaps).all()
                        and gaps.min() > 0 and (k != "balanced" or gaps.max() <= 2*gaps.min()+2e-10)):
                    raise ValueError("Bad matched comparison")
                limit = m["n"]


if __name__ == "__main__":
    with threadpool_limits(1):
        locks = orientation.locked()
        y, fold, h = fit._inputs()
        arms, support = design.load((0,), fold), design.support(fold)
        rows = []
        for i in FOLDS:
            rows.append(_fold(i, y, fold, h, arms, support, locks))
            print("Matched", i, flush=True)
        result = dict(split="fit", arms=list(ARMS), terms=list(TERMS), views=list(VIEWS), folds=rows)
        check_public(result)
        publish("ae_matched", result)
