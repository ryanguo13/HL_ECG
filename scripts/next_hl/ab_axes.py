"""Allocate existing AB MI ranking changes to four score terms in every order."""

from itertools import permutations

import numpy as np
from threadpoolctl import threadpool_limits

from . import direction, direction_cases, direction_design, direction_fit, k_cases, subspace_fit
from .c_cube import publish
from .energy_paths import _auc, project
from .order_ledger import _read
from .split import FOLDS

ARMS = ("ABoff", "AB", "ABs", "ABpool", "ABabs")
GROUPS = ("MI", "MI_only", "MI_norm", "MI_only_HYP_neg")
TERMS = ("old", "q", "common", "contrast")
ORDERS = tuple(permutations(range(4)))


def paths(truth, start, end, change):
    """Intermediate ranks are accounting devices. Retain the exact published endpoints."""
    if change.shape != (len(truth), 4) or not np.allclose(
            start + change.sum(1), end, atol=2e-10, rtol=0):
        raise ValueError("Inconsistent AB score terms")
    auc = np.empty(16)
    auc[0], auc[-1] = _auc(truth, start), _auc(truth, end)
    for bits in range(1, 15):
        auc[bits] = _auc(truth, start + change[:, (bits & (1 << np.arange(4))) != 0].sum(1))
    out = np.empty((24, 4))
    for i, order in enumerate(ORDERS):
        mask = 0
        for j in order:
            after = mask | (1 << j)
            out[i, j] = auc[after] - auc[mask]
            mask = after
    return out


def _terms(name, raw, code, coef):
    n = len(raw)
    if name == "ABoff":
        return np.column_stack((raw, np.zeros((n, 3))))
    q = code.shape[1] - 384
    if q != (0 if name == "ABs" else 24) or coef.shape != (3350 + q + 384, 5):
        raise ValueError("Unexpected AB layout")
    w = coef[2711:-639]
    occupancy = code[:, :q] @ w[:q, 1]
    common, contrast = (v[:, 1] for v in project(code[:, q:], w[q:]))
    return np.column_stack((raw - occupancy - common - contrast, occupancy, common, contrast))


def audit():
    y, fold, h = direction_fit._inputs()
    locks = direction.locked()
    published = _read("direction_cases")["groups"]
    rows = {}
    for i in FOLDS:
        here = fold == i
        ids, codes = direction_design.read((i,), fold, outer_only=True)
        if not np.array_equal(ids, np.flatnonzero(here)):
            raise ValueError("Different AB holdout")
        t, f, z, _ = subspace_fit._features((i,), fold)
        scores, pieces = {}, {}
        for name in ARMS:
            x = np.column_stack((t[here], f[here], z[here], codes[name]))
            model = k_cases._read(name, i, x, h[here], locks[name][i])
            scores[name] = model["scores"][:, 1]
            pieces[name] = _terms(name, scores[name], codes[name], model["coef"])
        labels = y[here].astype(bool)
        masks = direction_cases._masks(labels)
        for group in GROUPS:
            keep = masks[group][1]
            truth = labels[keep, 1]
            for name in ARMS:
                expected = published[group]["folds"][i]
                if (truth.sum() * (~truth).sum() != expected["pairs"] or
                        abs(1 - _auc(truth, scores[name][keep])
                            - expected["arms"][name]["loss"] / expected["pairs"]) > 1e-14):
                    raise ValueError("Different AB rankings or group")
            for ref in ARMS[:2]:
                for name in ARMS[1:]:
                    if name == ref:
                        continue
                    vector = paths(truth, scores[ref][keep], scores[name][keep],
                                   (pieces[name] - pieces[ref])[keep])
                    rows.setdefault(ref + "_to_" + name, {}).setdefault(group, []).append(vector.tolist())
    return dict(terms=list(TERMS), orders=[list(order) for order in ORDERS], folds=list(FOLDS), paths=rows)


if __name__ == "__main__":
    with threadpool_limits(1):
        result = audit()
    publish("ab_axes", result)
    for key, groups in result["paths"].items():
        for group, changes in groups.items():
            a = np.asarray(changes) * 1e6
            print(key, group, a.mean((0, 1)).round(1), "contrast",
                  a.mean(0)[:, 3].min().round(1), a.mean(0)[:, 3].max().round(1),
                  a.mean(1)[:, 3].round(1))
