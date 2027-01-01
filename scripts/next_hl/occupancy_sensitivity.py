"""Descriptive removal of validation records from fixed grouped-fit P rankings."""

from fractions import Fraction

import numpy as np
from threadpoolctl import threadpool_limits

from harness.metrics import SUPERCLASS_NAMES as CLASSES
from . import occupancy
from .c_cube import publish
from .constraint_pairs import _load
from .observe import index
from .split import FOLDS

REFS = ("K", "Pwhole", "Pshift", "Pmix")


def _endpoint(y, scores):
    """Twice the loss incident to each record. Each pair has one endpoint per side."""
    pos, neg = np.sort(scores[y]), np.sort(scores[~y])
    cost = np.empty(len(y), np.int64)
    if min(len(pos), len(neg)) < 2:
        raise ValueError("Removing a record would empty a class")
    cost[y] = 2 * len(neg) - (neg.searchsorted(scores[y]) + neg.searchsorted(scores[y], "right"))
    cost[~y] = pos.searchsorted(scores[~y]) + pos.searchsorted(scores[~y], "right")
    if cost[y].sum() != cost[~y].sum():
        raise ValueError("Endpoint totals differ")
    return cost


def _fold(labels, scores, refs=None):
    """Return integer loss numerators before and after every single deletion."""
    if (labels.dtype != bool or labels.shape != scores.shape or labels.shape[1] != len(CLASSES)
            or not np.isfinite(scores).all()):
        raise ValueError("Expected aligned labels and finite raw scores")
    incident = np.column_stack([_endpoint(y, s) for y, s in zip(labels.T, scores.T, strict=True)])
    loss = (incident * labels).sum(0)
    pos = labels.sum(0)
    neg = len(labels) - pos
    pairs = pos * neg
    if refs is not None:
        for j, k in enumerate(CLASSES):
            r = refs[k]
            if (r["positive"], r["negative"], r["pairs"], r["loss"] * 2) != (
                    pos[j], neg[j], pairs[j], loss[j]):
                raise ValueError("Registered ranking counts changed")
    return loss, pairs, loss - incident, pairs - np.where(labels, neg, pos)


def _stats(values, original):
    lo, hi = min(values), max(values)
    up, down = sum(v > 0 for v in values), sum(v < 0 for v in values)
    return dict(n=len(values), positive=up, negative=down, tied=len(values)-up-down,
                reversed=down if original > 0 else up if original < 0 else 0,
                minimum=float(lo), maximum=float(hi),
                change_min=float(lo-original), change_max=float(hi-original))


def _compare(p, ref):
    # Keep rational numbers up to the final report. A true tie is never counted
    # as a reversal because of rounding the two nearly equal AUROCs separately.
    if len(p) != len(FOLDS) or len(ref) != len(FOLDS):
        raise ValueError("Expected five outer folds")
    by_class, deleted = [], []
    for a, b in zip(p, ref, strict=True):
        if any(not np.array_equal(a[j], b[j]) for j in (1, 3)):
            raise ValueError("Mismatched validation supports")
        by_class.append([Fraction(n, d) for n, d in zip(
            (b[0] - a[0]).tolist(), (2*a[1]).tolist(), strict=True)])
        deleted.append(((b[2] - a[2]).tolist(), (2*a[3]).tolist()))
    folds = [sum(row) / len(CLASSES) for row in by_class]
    base = sum(folds) / len(folds)
    omit = [(sum(folds) - d) / (len(folds) - 1) for d in folds]
    all_records, held = [], []
    for i, (num, den) in enumerate(deleted):
        unchanged = sum(folds) - folds[i]
        records = []
        for ns, ds in zip(num, den, strict=True):
            macro = sum(Fraction(n, d) for n, d in zip(ns, ds, strict=True)) / len(CLASSES)
            records.append((unchanged + macro) / len(folds))
        held.append(dict(outer=i, delta=float(folds[i]), omit_fold=float(omit[i]),
                         omit_record=_stats(records, base)))
        all_records.extend(records)
    return dict(delta=float(base), omit_fold=_stats(omit, base), omit_record=_stats(all_records, base),
                folds=held, by_class={k: dict(delta=float(sum(v) / len(v)), folds=list(map(float, v)))
                                      for k, v in zip(CLASSES, zip(*by_class, strict=True), strict=True)})


def analyze():
    rows = occupancy.locked()
    rows.update(occupancy._references())
    y, fold = index()
    models = ("P", *REFS)
    counts = {k: [] for k in models}
    for i in FOLDS:
        labels = y[fold == i].astype(bool)
        raw, _ = _load(models, i, labels.shape, rows)
        for k, score in zip(models, raw, strict=True):
            counts[k].append(_fold(labels, score, rows[k][i]["classes"]))
    return dict(n=len(y), vs={k: _compare(counts["P"], counts[k]) for k in REFS},
                definitions=dict(
                    delta="P minus reference in equal-fold raw Macro-AUROC. Fixed grouped fit heads only.",
                    omit_fold="Delete one validation fold, weight the four remaining folds equally.",
                    omit_record="Delete one held-out record, recompute all five class rates in its fold, "
                                "keep five equal fold weights. Ties cost half. Reversal excludes equality.",
                    scope="Descriptive sensitivity only. No refitting, confidence intervals or new gate."))


if __name__ == "__main__":
    with threadpool_limits(1):
        report = analyze()
        publish("occupancy_sensitivity", report)
    for k, v in report["vs"].items():
        print(k, v["delta"], v["omit_fold"], v["omit_record"])
