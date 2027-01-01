"""Fit-only MI pair accounting for G and its two prespecified controls."""

from hashlib import sha256
import json

import numpy as np

from harness.metrics import SUPERCLASS_NAMES
from . import nested
from .metrics import _decisions, _groups
from .neighbors import MODELS as SHARED_FN_MODELS
from .overlap import _load, _loss_blocks
from .split import PUBLIC

MI = SUPERCLASS_NAMES.index("MI")
DESIGNS = {key: ("T",) + tuple(k + suffix for k in ("C", "G", "Gshift", "Gcount"))
           for key, suffix in (("primary", ""), ("joint", "_joint"))}
BASELINES = (*SHARED_FN_MODELS, "C_joint")
MODELS = tuple(dict.fromkeys((*BASELINES, *DESIGNS["primary"], *DESIGNS["joint"])))
FIELDS = ("loss", "fixed_vs_t", "introduced_vs_t", "retained_c", "fixed_vs_c", "introduced_vs_c")


def _references():
    records = {}
    for stage in ("first", "second"):
        records.update(json.loads((PUBLIC / f"grouped_{stage}.json").read_bytes())["folds"])
    data = json.loads((PUBLIC / "balanced_neighbors.json").read_bytes())["groups"]["MI_only"]
    if (tuple(r["fold"] for r in data["folds"]) != nested.FOLDS
            or sum(r["events"] for r in data["folds"]) != data["all_shared_fn"]["events"]
            or data["all_shared_fn"]["events"] != 523):
        raise ValueError("Original shared MI misses changed")
    return records, [r["events"] for r in data["folds"]]


def _inputs(y, outer, records, expected):
    _, mask = _groups(y.astype(bool, copy=False))["MI_only"]
    truth = y[mask, MI].astype(bool)
    score, prob = {}, {}
    for name in MODELS:
        raw, p = _load(nested.OOF, name, outer, y.shape)
        if name in BASELINES:
            row = records[name][outer]
            if (row["fold"] != outer
                    or row["scores_sha256"] != sha256(raw.astype("<f8").tobytes()).hexdigest()
                    or row["probabilities_sha256"] != sha256(p.astype("<f8").tobytes()).hexdigest()):
                raise ValueError(f"Original predictions changed for {name}, fold {outer}")
        score[name], prob[name] = raw[mask, MI], p[mask, MI]
    missed = truth & np.logical_and.reduce([prob[k] <= .5 for k in SHARED_FN_MODELS])
    if missed.sum() != expected:
        raise ValueError("Shared MI misses differ from the original fold count")
    return truth, score, prob, missed


def _fold(outer, models, truth, score, prob, missed):
    """Intersect changes on the same pair before summing. Integers encode half losses."""
    totals = np.zeros((len(FIELDS), len(models)), dtype=np.int64)
    common = {"both_fixed": 0, "both_introduced": 0}
    for _, loss in _loss_blocks(truth, np.stack([score[k] for k in models])):
        t, c = loss[:2]
        fixed = np.maximum(t - loss, 0)
        repair, cost = np.maximum(c - loss, 0), np.maximum(loss - c, 0)
        fields = (loss, fixed, np.maximum(loss - t, 0), np.minimum(fixed, fixed[1]), repair, cost)
        for i, values in enumerate(fields):
            totals[i] += values.sum(axis=(1, 2), dtype=np.int64)
        for key, mass in (("both_fixed", repair), ("both_introduced", cost)):
            common[key] += int(np.minimum(mass[2], mass[3]).sum())
    arms = {}
    for i, name in enumerate(models):
        d = _decisions(truth, prob[models[1]], prob[name])
        arms[name] = dict(zip(FIELDS, (totals[:, i] / 2).tolist(), strict=True),
                          wins_vs_c=d["wins"], losses_vs_c=d["losses"], fp=d["fp"], fn=d["fn"],
                          recovered_shared_fn=int((prob[name][missed] > .5).sum()))
    pos = int(truth.sum())
    neg = len(truth) - pos
    return dict(outer=outer, positive=pos, negative=neg, pairs=pos * neg, shared_fn=int(missed.sum()),
                arms=arms, g_vs_shift={key: n / 2 for key, n in common.items()})


def _summary(models, folds):
    total = {key: sum(r[key] for r in folds) for key in ("positive", "negative", "pairs", "shared_fn")}
    total["arms"] = {k: {field: sum(r["arms"][k][field] for r in folds)
                         for field in folds[0]["arms"][k]} for k in models}
    total["g_vs_shift"] = {key: sum(r["g_vs_shift"][key] for r in folds)
                           for key in folds[0]["g_vs_shift"]}
    for row in (*folds, total):
        t, c, g, shift, _ = (row["arms"][k] for k in models)
        for a in row["arms"].values():
            for key, ref in (("t", t), ("c", c)):
                if a["loss"] != ref["loss"] - a["fixed_vs_" + key] + a["introduced_vs_" + key]:
                    raise ValueError("Inconsistent pair accounting")
            if a["fp"] + a["fn"] != c["fp"] + c["fn"] - a["wins_vs_c"] + a["losses_vs_c"]:
                raise ValueError("Inconsistent decision accounting")
            a["retained_c_fraction"] = a["retained_c"] / c["fixed_vs_t"] if c["fixed_vs_t"] else None
        overlap = row["g_vs_shift"]
        for kind in ("fixed", "introduced"):
            for key, arm in (("g", g), ("shift", shift)):
                overlap[f"{key}_only_{kind}"] = arm[kind + "_vs_c"] - overlap["both_" + kind]
    return dict(models=list(models), folds=folds, total=total)


def analyze():
    """Sum only within-fold comparisons. The original missed set is fixed for both designs."""
    y, fold = nested.index()
    records, counts = _references()
    rows = {key: [] for key in DESIGNS}
    for outer, expected in zip(nested.FOLDS, counts, strict=True):
        args = _inputs(y[fold == outer], outer, records, expected)
        for key, models in DESIGNS.items():
            rows[key].append(_fold(outer, models, *args))
    return {
        "group": "MI_only", "shared_fn_models": list(SHARED_FN_MODELS),
        "definitions": {
            "loss": "Within-fold raw MI positive below negative costs 1, exact tie 0.5.",
            "baseline": "C in primary, C_joint in joint. Fixed and introduced are positive parts "
                        "of baseline minus arm loss and its reverse, separately for T and C.",
            "retained_c": "Per-pair minimum of C and arm repairs versus T. Fraction divides summed "
                          "mass by the corresponding C repairs, null when zero.",
            "g_vs_shift": "Per-pair minimum of G and Gshift repairs or costs versus C. Each only "
                          "field subtracts the common mass from that arm's corresponding total.",
            "decisions": "Strict p > 0.5. Wins and losses relative to the corresponding C. "
                         "Recovered counts use the original six-arm shared MI misses in both designs.",
        },
        **{key: _summary(models, rows[key]) for key, models in DESIGNS.items()},
    }
