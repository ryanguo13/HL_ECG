"""Descriptive order averages for existing fit heads. No fitting or model selection."""

from itertools import permutations

import numpy as np
from threadpoolctl import threadpool_limits

from harness.metrics import SUPERCLASS_NAMES as CLASSES
from . import coherence, coherence_design, constraint, k_cases, nested, observe
from .c_cube import publish
from .metrics import _groups
from .split import FOLDS

ARMS = ("O", "Oenergy", "Oshift", "Ocommon")
TERMS = ("old", "common", "contrast")


def project(x, w):
    """Within each normalized block/component, split the 16 axes orthogonally."""
    if x.ndim != 2 or not x.shape[1] or x.shape[1] % 384 or w.shape != (x.shape[1], 5):
        raise ValueError("Unexpected component layout")
    by_axis = x.reshape(len(x), -1, 16)
    common = by_axis.mean(2) @ w.reshape(-1, 16, 5).sum(1)
    return common, x @ w - common


def _auc(y, scores):
    neg = np.sort(scores[~y])
    pos = scores[y]
    if not len(neg) or not len(pos) or not np.isfinite(scores).all():
        raise ValueError("Undefined rank comparison")
    ranks = np.searchsorted(neg, pos, "left") + np.searchsorted(neg, pos, "right")
    return float(ranks.sum() / (2 * len(pos) * len(neg)))


def paths(truth, start, end, terms):
    """Use published endpoints. Intermediate rankings are for accounting only."""
    if len(terms) != 3 or not np.allclose(start + sum(terms), end, rtol=0, atol=2e-10):
        raise ValueError("Score increments do not close")
    auc = {0: _auc(truth, start), 7: _auc(truth, end)}
    for key in range(1, 7):
        auc[key] = _auc(truth, start + sum(terms[j] for j in range(3) if key & (1 << j)))
    contributions = np.empty((6, 3))
    for row, order in enumerate(permutations(range(3))):
        key = 0
        for j in order:
            nxt = key | (1 << j)
            contributions[row, j] = auc[nxt] - auc[key]
            key = nxt
    return np.array([auc[0], auc[7]]), contributions


def report(changes):
    """Average folds for each order before calculating the range over orders."""
    result = dict(delta=float(changes.sum(1).mean()))
    for k, values in zip(TERMS, changes.T, strict=True):
        result[k] = dict(mean=float(values.mean()), low=float(values.min()), high=float(values.max()))
    return result


def _fold(i, y, fold, z, locks):
    here = fold == i
    labels, extra = y[here].astype(bool), z[here]
    t = nested.t_matrix((i,), fold)[here]
    base = k_cases._read("K", i, t, extra, locks["K"][i])
    codes = coherence_design.load((i,), fold)
    groups = {k: (k, np.ones(len(t), bool)) for k in CLASSES}
    groups.update({g: _groups(labels)[g] for g in constraint.GROUPS})
    result = {}
    for name in ARMS:
        code = codes[name][here]
        arm = k_cases._read(name, i, np.column_stack((t, code)), extra, locks[name][i])
        w, start, end = arm["coef"], base["scores"], arm["scores"]
        common, contrast = project(code, w[t.shape[1]:-639])
        diff = np.vstack((w[:1895], w[-639:])) - base["coef"]
        old = t @ diff[:1895] + extra @ diff[1895:]
        # The fixed intercept difference cancels in every pair margin.
        with (np.load(nested.OOF / name / f"{i}.npz", allow_pickle=False) as a,
              np.load(nested.OOF / "K" / f"{i}.npz", allow_pickle=False) as b):
            old += a["bias"] - b["bias"]
        per = result[name] = {}
        for g, (cls, mask) in groups.items():
            j = CLASSES.index(cls)
            endpoints, per[g] = paths(labels[mask, j], start[mask, j], end[mask, j],
                                      [v[mask, j] for v in (old, common, contrast)])
            section = "classes" if g in CLASSES else "groups"
            expected = [locks[k][i][section][g]["auroc"] for k in ("K", name)]
            np.testing.assert_allclose(endpoints, expected, rtol=0, atol=1e-14)
        per["macro"] = np.mean([per[c] for c in CLASSES], axis=0)
    return result


def analyze():
    z = constraint.audited_inputs(False)
    locks = {"K": constraint.published()["folds"]["K"], **coherence.locked()}
    y, fold = observe.index()
    rows = [_fold(i, y, fold, z, locks) for i in FOLDS]
    results = {}
    for name in ARMS:
        results[name] = {}
        for g in rows[0][name]:
            a = np.stack([r[name][g] for r in rows])
            results[name][g] = dict(**report(a.mean(0)), fold_means=a.mean(1).tolist())
    return dict(split="fit", reference="K", metric="within-fold AUROC, higher is better",
                terms=list(TERMS), orders=6, folds=list(FOLDS), arms=results)


if __name__ == "__main__":
    with threadpool_limits(1):
        data = analyze()
    publish("energy_paths", data)
    for name, groups in data["arms"].items():
        print(name)
        for key, vals in groups.items():
            print(key, *(f"{v:+.7f}" for v in [vals["delta"], *(vals[k]["mean"] for k in TERMS)]))
