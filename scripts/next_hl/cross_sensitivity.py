"""Descriptive AC deletion sensitivity on locked grouped-fit scores. No refitting."""

from fractions import Fraction
from math import isclose

import numpy as np

from . import cross, cross_cases
from .c_cube import publish
from .constraint_pairs import _load
from .observe import index
from .occupancy_sensitivity import _endpoint
from .order_ledger import _read
from .split import FOLDS

CLASSES = cross_cases.CLASSES
MODELS = cross_cases.MODELS
GROUPS = (*CLASSES, "MI_only", "MI_norm", "STTC_MI")
REFS = ("P", "ACdiag", "ACshift", "ACabs", "ACrms", "ACoff", "ACraw", "ACcross", "T", "K")


def _counts(y, scores, mask):
    """Twice the loss and denominator after dropping each row, including nonmembers."""
    if (y.dtype != bool or mask.dtype != bool or mask.shape != y.shape or y.ndim != 1
            or scores.ndim != 2 or scores.shape[1] != len(y) or not np.isfinite(scores).all()):
        raise ValueError("Invalid aligned AC group")
    active = y[mask]
    pos, neg = int(active.sum()), int((~active).sum())
    incident = np.zeros(scores.shape, dtype=np.int64)
    incident[:, mask] = np.stack([_endpoint(active, s[mask]) for s in scores])
    loss = incident[:, y].sum(1)
    pairs = pos * neg
    return loss, pairs, loss[:, None] - incident, pairs - mask * np.where(y, neg, pos)


def _contrast(counts, j, k):
    loss, pairs, remaining, den = counts
    full = Fraction(int(loss[k] - loss[j]), 2*pairs)
    deleted = [Fraction(n, d) for n, d in zip((remaining[k] - remaining[j]).tolist(),
                                               (2*den).tolist(), strict=True)]
    return full, deleted


def _macro(rows):
    return (sum(x for x, _ in rows) / len(rows),
            [sum(z)/len(rows) for z in zip(*(v for _, v in rows), strict=True)])


def _sensitivity(rows, minimum=None):
    if len(rows) != 5:
        raise ValueError("Expected five AC outer folds")
    folds = [d for d, _ in rows]
    total = sum(folds)
    omit = [(total - d) / 4 for d in folds]
    deleted = [(total - d + x) / 5 for d, values in rows for x in values]
    record = dict(n=len(deleted), low=float(min(deleted)), high=float(max(deleted)),
                  negative=sum(x < 0 for x in deleted), ties=deleted.count(0))
    if minimum is not None:
        record["below_margin"] = sum(x < minimum for x in deleted)
    return dict(delta=float(total / 5), folds=list(map(float, folds)), omit=list(map(float, omit)),
                record=record)


def _ranking(scores):
    """The permutation alone would miss a change from tied to strictly ordered."""
    order = np.argsort(scores, kind="stable")
    return order, np.diff(scores[order]) == 0


def _verify_order(raw, models):
    for j, key in enumerate(CLASSES):
        if key == "MI":
            continue
        a = _ranking(raw[models.index("AC"), :, j])
        for name in cross.NAMES[1:]:
            b = _ranking(raw[models.index(name), :, j])
            if any(not np.array_equal(u, v) for u, v in zip(a, b, strict=True)):
                raise ValueError("Different non-MI ordering in AC controls")


def _partition(labels, raw, groups, i):
    _verify_order(raw, MODELS)
    result = {}
    masks = cross_cases._masks(labels)
    for key in GROUPS:
        cls, mask = masks[key]
        if key in CLASSES:
            mask = np.ones(len(labels), bool)
        j = CLASSES.index(cls)
        y = labels[:, j]
        counts = _counts(y, raw[:, :, j], mask)
        row = groups[key]["folds"][i]
        if (row["outer"] != i or row["positive"] != int(y[mask].sum())
                or row["negative"] != int((~y[mask]).sum()) or row["pairs"] != counts[1]
                or any(row["arms"][k]["loss"]*2 != x for k, x in zip(MODELS, counts[0], strict=True))):
            raise ValueError("AC incidence does not reproduce public fold totals")
        result[key] = counts
    return result


def _compare(parts, name):
    j, k = MODELS.index("AC"), MODELS.index(name)
    metrics = ("MI", "MI_only", "MI_norm")
    if name in ("P", "T"):
        metrics += ("STTC_MI",)
    if name == "T":
        metrics += tuple(c for c in CLASSES if c != "MI")
    if name == "K":
        metrics = ("MI",)
    rows = {g: [_contrast(p[g], j, k) for p in parts] for g in metrics}
    if name in cross.NAMES:
        # Checked identical complete weak orders before reducing to one class.
        rows["macro"] = [(d/5, [v/5 for v in vals]) for d, vals in rows["MI"]]
    elif name in ("P", "T"):
        rows["macro"] = [_macro([_contrast(p[g], j, k) for g in CLASSES]) for p in parts]
    margin = {"P": Fraction(1, 10000), "T": Fraction(1, 1000)}.get(name)
    return {g: _sensitivity(v, margin if g == "macro" else None) for g, v in rows.items()}


def check_public(result, data, cases):
    if (result["n"] != 17072 or result["split"] != "fit" or tuple(result["vs"]) != REFS
            or result["models"] != list(MODELS)):
        raise ValueError("Changed AC sensitivity scope")
    for name, panel in result["vs"].items():
        expected = {"MI"} if name == "K" else {"MI", "MI_only", "MI_norm", "macro"}
        if name in ("T", "P"):
            expected.add("STTC_MI")
        if name == "T":
            expected.update(CLASSES)
        if set(panel) != expected:
            raise ValueError("Incomplete AC sensitivity comparison")
        for key, r in panel.items():
            if key == "macro":
                folds = [a["macro"]["auroc"] - b["macro"]["auroc"] for a, b in
                         zip(data["folds"]["AC"], data["folds"][name], strict=True)]
            else:
                folds = [(f["arms"][name]["loss"] - f["arms"]["AC"]["loss"]) / f["pairs"]
                         for f in cases["groups"][key]["folds"]]
            omit = [(sum(folds)-d)/4 for d in folds]
            if (len(folds) != 5 or any(not isclose(a, b, rel_tol=0., abs_tol=1e-15) for a, b in
                    zip([*folds, *omit, sum(folds)/5], [*r["folds"], *r["omit"], r["delta"]], strict=True))):
                raise ValueError("AC deletion fold rates changed")
            s = r["record"]
            if (s["n"] != result["n"] or not 0 <= s["negative"] <= s["n"] - s["ties"] <= s["n"]
                    or not -1 <= s["low"] <= r["delta"] <= s["high"] <= 1
                    or (s["negative"] > 0) != (s["low"] < 0)
                    or (s["negative"] == s["n"]) != (s["high"] < 0)):
                raise ValueError("Inconsistent AC single-record sensitivity")
            if name in ("T", "P") and key == "macro":
                threshold = .001 if name == "T" else .0001
                if not 0 <= s["below_margin"] <= s["n"] or (s["below_margin"] > 0) != (s["low"] < threshold):
                    raise ValueError("AC macro margin changed")


def analyze():
    data, cases = _read("grouped_cross"), _read("cross_cases")
    cross._check(data)
    cross_cases.check_public(cases, data["folds"])
    if data["decisions"] != {"AC": cross.gate(data, cases)}:
        raise ValueError("Different AC gate")
    y, fold = index()
    parts = []
    for i in FOLDS:
        labels = y[fold == i].astype(bool)
        raw, _ = _load(MODELS, i, labels.shape, data["folds"])
        parts.append(_partition(labels, raw, cases["groups"], i))
    result = dict(split="fit", n=len(y), models=list(MODELS), vs={k: _compare(parts, k) for k in REFS},
                  definition="AC minus comparator in raw AUROC, or decrease in group inversion rate. "
                             "Folds 0..4, ties cost half. Omit averages the other four folds. Record "
                             "deletes each held-out row once and recomputes denominators in that fold "
                             "only. Nonmembers leave group rates unchanged. Fixed heads, no inference.")
    check_public(result, data, cases)
    return result


if __name__ == "__main__":
    report = analyze()
    publish("cross_sensitivity", report)
    for name, panel in report["vs"].items():
        print(name, {k: v["record"]["negative"] for k, v in panel.items()})
