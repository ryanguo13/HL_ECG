"""Read the AJ grouped-fit heads and account for margin changes on identical pairs."""

import numpy as np
from threadpoolctl import threadpool_limits

from . import aj_margins_projection as proj, steady, steady_cases as cases, steady_fit as fit
from .ae_margins import _layers
from .af_margins import _hits
from .ag_margins import ATOL, CELL, _effects
from .ah_margins import GROUPS, _masks
from .ai_margins import _swap
from .c_cube import publish
from .constraint_pairs import _load
from .order_ledger import _read
from .split import FOLDS


SWAPS = ("AJsame", "AJflat", "AJturn")
DELETED = ("AJr", "AJq", "AJoff")


def _swaps(v, slopes):
    changes = {}
    for name in SWAPS:
        # All controls have exactly the same W. Only the two p vectors are exchanged.
        changes[name] = np.stack([
            (proj.contributions(v, slopes[h], "AJ")-proj.contributions(v, slopes[h], name))[:, :, 1::2]
            for h in ("AJ", name)], axis=-1)
    return changes


def _flips(truth, start, end, delta, projection):
    """Half-pair sums on actual flips. The projection is subtracted from each new term."""
    p, n, _, bad = _layers(truth, np.column_stack((start, end, start, end)))
    old = delta[p, :6]-delta[n, :6]
    terms = delta[p, 6:]-delta[n, 6:]
    taken = projection[p]-projection[n]
    before, after = start[p]-start[n], end[p]-end[n]
    a, b = old.sum(1), terms.sum(1)
    np.testing.assert_allclose(a, -taken.sum(1), atol=ATOL, rtol=0)
    np.testing.assert_allclose(before+a+b, after, atol=ATOL, rtol=0)
    table = np.column_stack((before, old, terms, after, taken))
    out = {}
    for key, loss in (("repair", False), ("new", True)):
        m = bad[:, 1] == loss
        out[key] = dict(n=int(m.sum())/2, opposite=int(np.sum(m & (a*b < 0)))/2,
                        pos=len(np.unique(p[m])), neg=len(np.unique(n[m])),
                        sums=(table[m].sum(0)/2).tolist())
    return out


def _deletions(truth, raw, parts):
    q, r = parts[:, 6:8].sum(1), parts[:, 8:10].sum(1)
    end = raw["AJ"]
    out = {}
    for name, removed in zip(DELETED, (q, r, q+r), strict=True):
        fixed = end-removed
        _, _, _, bad = _layers(truth, np.column_stack((end, fixed, raw[name], end)))
        f, a = bad[:, 1] != bad[:, 0], bad[:, 2] != bad[:, 0]
        out[name] = row = {}
        for key, keep in (("both", f & a), ("fixed_only", f & ~a), ("refit_only", a & ~f)):
            row[key] = [int(np.sum(keep & (bad[:, 0] == err)))/2 for err in (False, True)]
        for key, scores in (("fixed", fixed), ("refit", raw[name])):
            row[key] = _hits(truth, end)-_hits(truth, scores)
            rep, new = np.add(row["both"], row[key+"_only"])
            if rep-new != row[key]:
                raise ValueError("AJ deletion does not close")
    return out


def _panel(truth, raw, parts, projected, swaps):
    end = raw["AJ"]
    versus = {}
    for name in ("AC", *SWAPS):
        start = raw[name]
        delta = parts["AJ"]-parts[name]
        taken = projected["AJ"]-projected[name]
        residual = delta[:, 6:]-taken
        row = _effects(truth, start, end, residual)
        row["direct"] = _effects(truth, start, end, np.column_stack(
            (delta[:, :6].sum(1), delta[:, 6:])))["contributions"]
        row["flips"] = flip = _flips(truth, start, end, delta, taken)
        if row["net"] != flip["repair"]["n"]-flip["new"]["n"]:
            raise ValueError("AJ flip table does not close")
        if name in SWAPS:
            row["fixed_input"] = _swap(truth, start, end, swaps[name])
        versus[name] = row
    deletion = _deletions(truth, raw, parts["AJ"])
    if versus["AC"]["net"] != deletion["AJoff"]["refit"]:
        raise ValueError("AJoff differs from AC")
    return dict(positive=int(truth.sum()), negative=int((~truth).sum()),
                pairs=int(truth.sum()*(~truth).sum()), vs=versus, deletion=deletion)


def finish(locks, y, fold, checks, rows):
    if any(tuple(row["chosen"]) != CELL for k in ("AC", *fit.NAMES) for row in locks[k]):
        raise ValueError("AJ audit requires a uniform selected grid")
    public = _read("steady_cases")
    groups = {g: [] for g in GROUPS}
    partitions = []
    for i, (summary, raw, parts, projected, slopes, v) in zip(FOLDS, rows, strict=True):
        labels = y[fold == i].astype(bool)
        if summary["held"] != [i] or summary["n_held"] != len(labels):
            raise ValueError("Incorrect AJ outer partition")
        partitions.append(summary)
        scores, prob = _load(cases.MODELS, i, labels.shape, locks)
        for name, value in raw.items():
            np.testing.assert_array_equal(value, scores[cases.MODELS.index(name)][:, proj.TARGETS])
        for k, cell in cases._strata(labels, scores).items():
            old = public["hyp_no_sttc_by_positive"][k]["folds"][i]
            if any(old[field] != x for field, x in cell.items()):
                raise ValueError("AJ positive stratum drift")
        swaps = _swaps(v, slopes)
        masks = _masks(labels)
        for g in GROUPS:
            target, use = masks[g]
            c = cases.CLASSES.index(target)
            j = proj.TARGETS.index(c)
            truth = labels[use, c]
            if g in public["groups"] and cases._partition(truth, scores[:, use, c], prob[:, use, c]) != (
                    public["groups"][g]["patterns"][i]):
                raise ValueError("AJ public ranking bitmap changed")
            views = [{k: a[use, j] for k, a in view.items()} for view in (raw, parts, projected, swaps)]
            groups[g].append(_panel(truth, *views))
        print("AJ outer", i, [rows[-1]["vs"]["AJsame"]["net"] for rows in groups.values()], flush=True)
    return dict(split="fit", n=len(y), grid=list(CELL), old=list(proj.OLD), new=list(proj.NEW),
                outputs=["STTC", "HYP"], checks=checks, partitions=partitions, groups=groups,
                definitions=dict(
                    checks="W is AJsame. p is the scaled code difference, compressed by sum/sqrt(n). "
                           "Cross is twice the inner product. Each has its own B denominator.",
                    geometry="Train-centered W, its time-constant projection W_dc or p from the named arm. "
                             "Ridge shared = <Y,PY>/||Y||². Old entries are signed shares. Gain = "
                             "1-||Y-PY||²/||Y||² on training or held rows, relative to the training mean.",
                    scores="Shared uses actual slopes in each arm. Change = new-block score minus AJsame "
                           "new-block score. Residual removes the old projection. STTC then HYP.",
                    vs="AJ minus reference. Net repairs in half-pairs. Contributions average all insertion "
                       "orders of the four new score differences after subtracting their old projections. "
                       "Direct averages the six old differences as one term followed by the four raw terms.",
                    flips="Sums on actual repairs and new errors. Start gap, six old changes, four new "
                          "changes, end gap, then four projections whose sum is the negative old change. "
                          "Opposite compares combined old and combined new changes.",
                    fixed_input="Q, R, both. Switch from control to AJ under AJ slopes then control slopes.",
                    deletion="AJ vs removing Q, R or both under fixed AJ slopes or actual stored refits. "
                             "Both, fixed_only and refit_only are disjoint [AJ repairs, AJ new errors].",
                    HYP_no_STTC="Both endpoints lack STTC. Suffix restricts only positives by MI and CD."))


def audit():
    locks = steady.locked()
    y, fold, h = fit._inputs()
    support, blocks = fit.design._read(fold, codes=True)
    packed, checks = proj.pack(blocks, support)
    rows = (proj.partition((i,), y, fold, h, blocks, support, packed) for i in FOLDS)
    return finish(locks, y, fold, checks, rows)


if __name__ == "__main__":
    with threadpool_limits(3):
        publish("aj_margins", audit())
