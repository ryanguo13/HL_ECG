"""Within-fold MI_only repairs for C and its three-block ablations."""

import numpy as np

from harness.metrics import SUPERCLASS_NAMES
from . import nested
from .metrics import _decisions, _groups
from .overlap import _load, _loss_blocks


MODELS = ("T", "C0", "Ct", "Cp", "Cs", "Ctp", "Cts", "Cps", "C")
_MI = SUPERCLASS_NAMES.index("MI")
_FIELDS = ("loss", "fixed_vs_t", "introduced_vs_t", "retained_c", "shared_introduced",
           "fixed_vs_c0", "introduced_vs_c0", "fixed_vs_c", "introduced_vs_c",
           "retained_c_unique")


def _fold(y, outer):
    _, mask = _groups(y.astype(bool, copy=False))["MI_only"]
    truth = y[mask, _MI].astype(bool)
    data = [_load(nested.OOF, name, outer, y.shape) for name in MODELS]
    scores, prob = (np.stack([a[mask, _MI] for a in items]) for items in zip(*data, strict=True))
    totals = np.zeros((len(_FIELDS), len(MODELS)), dtype=np.int64)
    for _, loss in _loss_blocks(truth, scores):
        # All arithmetic here is twice the pair loss, including half-ties.
        t, c0, c = loss[0], loss[1], loss[-1]
        fixed, added = np.maximum(t - loss, 0), np.maximum(loss - t, 0)
        # Remove C0's repairs on each individual pair before intersecting.
        # A half repair shared with C0 cannot count as a unique C repair.
        unique = np.maximum(fixed - fixed[1], 0)
        fields = (loss, fixed, added, np.minimum(fixed, fixed[-1]),
                  np.minimum(added, added[-1]), np.maximum(c0 - loss, 0),
                  np.maximum(loss - c0, 0), np.maximum(c - loss, 0),
                  np.maximum(loss - c, 0), np.minimum(unique, unique[-1]))
        for i, values in enumerate(fields):
            totals[i] += values.sum(axis=(1, 2), dtype=np.int64)
    arms = {}
    for i, name in enumerate(MODELS):
        decisions = _decisions(truth, prob[-1], prob[i])
        arms[name] = dict(zip(_FIELDS, (totals[:, i] / 2).tolist(), strict=True),
                          wins_vs_c=decisions["wins"], losses_vs_c=decisions["losses"])
    pos = int(truth.sum())
    neg = len(truth) - pos
    return dict(outer=outer, positive=pos, negative=neg, pairs=pos * neg, arms=arms)


def _finish(row):
    arms = row["arms"]
    t, c0, c = (arms[name] for name in ("T", "C0", "C"))
    for a in arms.values():
        for key, ref in (("t", t), ("c0", c0), ("c", c)):
            if a["loss"] != ref["loss"] - a["fixed_vs_" + key] + a["introduced_vs_" + key]:
                raise ValueError("Inconsistent pair losses")
        a["c_only_fixed"] = c["fixed_vs_t"] - a["retained_c"]
        a["c_only_introduced"] = c["introduced_vs_t"] - a["shared_introduced"]
        for key in ("retained_c", "retained_c_unique"):
            a[key + "_fraction"] = a[key] / c[key] if c[key] else None


def analyze():
    """Sum matched losses within folds. Do not pool scores across dictionaries."""
    y, fold = nested.index()
    folds = [_fold(y[fold == outer], outer) for outer in nested.FOLDS]
    total = {key: sum(r[key] for r in folds) for key in ("positive", "negative", "pairs")}
    total["arms"] = {
        name: {key: sum(r["arms"][name][key] for r in folds) for key in folds[0]["arms"][name]}
        for name in MODELS
    }
    for row in (*folds, total):
        _finish(row)
    return {
        "group": "MI_only", "models": list(MODELS),
        "definitions": {
            "loss": "Within-fold raw MI positive below negative costs 1, tie costs 0.5.",
            "direction": "Each arm versus the named baseline. fixed_vs_c is an error introduced "
                         "by C relative to that arm. wins_vs_c and losses_vs_c use strict p > 0.5.",
            "retained_c": "Intersection of arm and C repairs versus T, using the minimum per pair. "
                          "shared_introduced analogously intersects added errors.",
            "retained_c_unique": "Intersect only repairs beyond C0 on each pair. Fractions divide "
                                 "by C's corresponding mass and are null for an empty denominator.",
        },
        "folds": folds, "total": total,
    }
