"""Paired changes in the registered MI and STTC subgroups, within fit folds."""

import json

import numpy as np

from harness.metrics import SUPERCLASS_NAMES
from .decide import prediction
from .metrics import _decisions, _groups
from .observe import index
from .overlap import _loss_blocks
from .split import FOLDS, PUBLIC
from .trajectory_pairs import DIGESTS, _sum_counts

REFERENCES = ("T", "Hloop", "C")
MODELS = (*REFERENCES, "Iwave", "Isort", "Irel", "Iamp")
DIRECT = (("Iwave", "Isort"), ("Irel", "Iwave"), ("Irel", "Iamp"))
FIELDS = ("loss", "fixed_vs_t", "introduced_vs_t", "fixed_vs_hloop", "introduced_vs_hloop",
          "retained_hloop", "repaired_hloop_new")


def _fold(truth, scores, prob):
    """Intersect half-loss changes on each pair before summing over blocks."""
    totals = np.zeros((len(MODELS), len(FIELDS)), np.int64)
    direct = np.zeros((len(DIRECT), 2), np.int64)
    for _, loss in _loss_blocks(truth, scores):
        t, h = loss[:2]
        ft, nt = np.maximum(t - loss, 0), np.maximum(loss - t, 0)
        fh = np.maximum(h - loss, 0)
        values = (loss, ft, nt, fh, np.maximum(loss - h, 0), np.minimum(ft, ft[1]), np.minimum(fh, nt[1]))
        for j, a in enumerate(values):
            totals[:, j] += a.sum(axis=(1, 2), dtype=np.int64)
        for j, (key, ref) in enumerate(DIRECT):
            delta = loss[MODELS.index(ref)] - loss[MODELS.index(key)]
            direct[j] += np.maximum(delta, 0).sum(), np.maximum(-delta, 0).sum()
    arms = {}
    for i, name in enumerate(MODELS):
        d = _decisions(truth, prob[1], prob[i])
        arms[name] = dict(zip(FIELDS, (totals[i] / 2).tolist(), strict=True),
                          wins_vs_hloop=d["wins"], losses_vs_hloop=d["losses"], fp=d["fp"], fn=d["fn"])
    p, n = int(truth.sum()), int((~truth).sum())
    return dict(positive=p, negative=n, pairs=p * n, arms=arms,
                direct={f"{key}_vs_{ref}": dict(fixed=float(f / 2), introduced=float(a / 2))
                        for (key, ref), (f, a) in zip(DIRECT, direct, strict=True)})


def _summary(rows):
    total = _sum_counts(rows)
    for outer, row in zip(FOLDS, rows, strict=True):
        row["outer"] = outer
    for row in (*rows, total):
        arms = row["arms"]
        h = arms["Hloop"]
        for a in arms.values():
            for ref in ("T", "Hloop"):
                change = a["introduced_vs_" + ref.lower()] - a["fixed_vs_" + ref.lower()]
                if a["loss"] != arms[ref]["loss"] + change:
                    raise ValueError("Inconsistent pair accounting")
            if a["fp"] + a["fn"] != h["fp"] + h["fn"] - a["wins_vs_hloop"] + a["losses_vs_hloop"]:
                raise ValueError("Inconsistent decision accounting")
            for name, denom in (("retained_hloop", h["fixed_vs_t"]),
                                ("repaired_hloop_new", h["introduced_vs_t"])):
                a[name + "_fraction"] = a[name] / denom if denom else None
        for k, ref in DIRECT:
            d = row["direct"][f"{k}_vs_{ref}"]
            if arms[k]["loss"] != arms[ref]["loss"] - d["fixed"] + d["introduced"]:
                raise ValueError("Inconsistent direct comparison")
    return dict(folds=rows, total=total)


def analyze():
    records = json.loads((PUBLIC / "grouped_repolarization.json").read_bytes())["folds"]
    previous = json.loads((PUBLIC / "grouped_trajectory.json").read_bytes())["folds"]
    y, fold = index()
    groups = {"MI_only": [], "STTC_MI": []}
    for outer in FOLDS:
        labels = y[fold == outer].astype(bool)
        scores, prob = [], []
        for k in MODELS:
            raw, p, saved = prediction(k, outer)
            for source in (records, previous) if k in REFERENCES else (records,):
                lock = source[k][outer]
                if (lock["fold"] != outer or raw.shape != labels.shape or p.shape != labels.shape
                        or any(lock[field] != saved[field] for field in DIGESTS)):
                    raise ValueError(f"Changed predictions for {k}, fold {outer}")
            scores.append(raw)
            prob.append(p)
        scores, prob = np.stack(scores), np.stack(prob)
        masks = _groups(labels)
        for group, rows in groups.items():
            target, mask = masks[group]
            c = SUPERCLASS_NAMES.index(target)
            row = _fold(labels[mask, c], scores[:, mask, c], prob[:, mask, c])
            for k in MODELS:
                lock = records[k][outer]["groups"][group]
                if row["pairs"] != lock["pairs"] or row["arms"][k]["loss"] != lock["loss"]:
                    raise ValueError(f"Registered losses differ for {k}, {group}, fold {outer}")
            rows.append(row)
    return {
        "models": list(MODELS),
        "definitions": {
            "loss": "Within-fold raw positive below negative costs 1, exact tie 0.5. "
                    "Totals pool within-fold counts only. Groups may overlap.",
            "changes": "Per-pair positive parts of reference minus arm loss and its reverse. "
                       "In X_vs_Y the reference is Y. Decision wins and losses use strict p > 0.5.",
            "retained_hloop": "Per-pair minimum of Hloop and arm repairs against T.",
            "repaired_hloop_new": "Per-pair minimum of Hloop's increases over T and arm repairs "
                                  "against Hloop. Fractions use Hloop repairs and increases over T "
                                  "respectively, null for an empty denominator.",
        },
        "groups": {k: _summary(rows) for k, rows in groups.items()},
    }
