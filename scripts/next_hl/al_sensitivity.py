"""Exact grouped-fit AL gate margins with fixed outer heads and membership."""
from fractions import Fraction

import numpy as np

from . import warp, warp_cases
from .c_cube import publish
from .constraint_pairs import _load
from .cross_sensitivity import _contrast, _counts, _macro, _sensitivity
from .observe import index
from .order_ledger import _read
from .split import FOLDS

CLASSES = warp_cases.CLASSES
GROUPS = (*CLASSES, "MI_only", "MI_norm", "STTC_MI", "HYP_no_STTC")
MODELS = ("AL", "AC", "ALsame", "ALshift", "ALflip", "T", "K", "P", "ALoff")
MACRO_MIN = {"AC": Fraction(1, 10000), "T": Fraction(1, 1000)}


def _part(y, raw, groups, i):
    masks = warp_cases._masks(y)
    counts = {}
    for key in GROUPS:
        label, mask = masks[key]
        if key in CLASSES:
            mask = np.ones(len(y), bool)
        j = CLASSES.index(label)
        data = _counts(y[:, j], raw[:, :, j], mask)
        r = groups[key]["folds"][i]
        if (r["outer"] != i or r["positive"] != int(y[mask, j].sum()) or
                r["pairs"] != data[1] or any(r["arms"][k]["loss"] * 2 != v
                    for k, v in zip(MODELS, data[0], strict=True))):
            raise ValueError("AL endpoint totals differ from the locked fold")
        counts[key] = data
    return counts


def _row(rows, minimum=None):
    out = _sensitivity(rows, minimum)
    # Exact arithmetic for strict comparisons. Nonmembers produce no change.
    total = sum(d for d, _ in rows)
    out["nonpositive_by_fold"] = [
        sum(total - d + x <= 0 for x in values) for d, values in rows]
    if minimum is not None:
        out["below_by_fold"] = [
            sum(total - d + x < 5 * minimum for x in values) for d, values in rows]
    return out


def _compare(parts, ref):
    k = MODELS.index(ref)
    metrics = GROUPS if ref in ("AC", "T") else (("MI",) if ref in ("K", "P")
                                                else ("STTC", "HYP", "STTC_MI", "HYP_no_STTC"))
    rows = {key: [_contrast(p[key], 0, k) for p in parts] for key in metrics}
    if ref not in ("K", "P"):
        rows["macro"] = [_macro([_contrast(p[g], 0, k) for g in CLASSES]) for p in parts]
        rows["target"] = [_macro([rows[g][i] for g in ("STTC", "HYP")]) for i in FOLDS]
    return {key: _row(r, MACRO_MIN.get(ref) if key == "macro" else None)
            for key, r in rows.items()}


def analyze():
    folds = warp.locked()
    groups = _read("warp_cases")["groups"]
    labels, fold = index()
    parts = []
    for i in FOLDS:
        y = labels[fold == i].astype(bool)
        raw, _ = _load(MODELS, i, y.shape, folds)
        parts.append(_part(y, raw, groups, i))
    return dict(split="fit", n=len(labels), vs={k: _compare(parts, k) for k in MODELS[1:]},
                definition="AL minus reference raw AUROC or reference minus AL inversion rate. "
                "Target averages STTC and HYP. Equal fold weights, half ties. Omit one fold "
                "or delete one record and all incident pairs in its fold. No refitting. "
                "Below uses the registered macro minimum. Nonpositive includes zero.")


if __name__ == "__main__":
    publish("al_sensitivity", analyze())
