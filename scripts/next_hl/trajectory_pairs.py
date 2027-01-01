"""Within-fold MI pair accounting for the four primary trajectory arms."""

import json

import numpy as np

from . import order
from .decide import prediction
from .metrics import _decisions, _groups
from .observe import index
from .order_pairs import MI, SHARED_FN_MODELS, _references
from .overlap import _loss_blocks
from .split import FOLDS, PUBLIC

ARMS = ("Hphase", "Hsort", "Hloop", "Habs")
MODELS = ("T", "C", "G", *ARMS)
DIRECT = (("Hphase", "Hsort"), ("Hloop", "Hphase"), ("Hloop", "Habs"))
FIELDS = ("loss", "fixed_vs_t", "introduced_vs_t", "fixed_vs_c", "introduced_vs_c",
          "fixed_vs_g", "introduced_vs_g", "retained_c", "retained_g", "fixed_shared_cg")
DIGESTS = ("scores_sha256", "probabilities_sha256")


def _records():
    original, counts = _references()  # original six arms and 523-miss lock
    previous = json.loads((PUBLIC / "grouped_order.json").read_bytes())["folds"]
    current = json.loads((PUBLIC / "grouped_trajectory.json").read_bytes())["folds"]
    for name in ("T", "C", "G"):
        for outer in FOLDS:
            row = current[name][outer]
            for source in (previous,) if name == "G" else (original, previous):
                old = source[name][outer]
                if old["fold"] != outer or any(old[k] != row[k] for k in DIGESTS):
                    raise ValueError(f"Changed trajectory reference for {name}")
    return original | {k: current[k] for k in MODELS}, counts


def _inputs(y, supported, outer, records, expected):
    _, mask = _groups(y.astype(bool, copy=False))["MI_only"]
    truth = y[mask, MI].astype(bool)
    score, prob = {}, {}
    for name in (*SHARED_FN_MODELS, "G", *ARMS):
        raw, p, saved = prediction(name, outer)
        row = records[name][outer]
        if (row["fold"] != outer or raw.shape != y.shape or p.shape != y.shape
                or any(row[k] != saved[k] for k in DIGESTS)):
            raise ValueError(f"Changed predictions for {name}, fold {outer}")
        score[name], prob[name] = raw[mask, MI], p[mask, MI]
    missed = truth & np.logical_and.reduce([prob[k] <= .5 for k in SHARED_FN_MODELS])
    if missed.sum() != expected:
        raise ValueError("Original MI shared miss count changed")
    return truth, supported[mask], score, prob, missed


def _rank(truth, scores):
    """All pair intersections precede reduction. Integer units are half losses."""
    total = np.zeros((len(MODELS), len(FIELDS)), dtype=np.int64)
    direct = np.zeros((len(DIRECT), 2), dtype=np.int64)
    shared = 0
    for _, loss in _loss_blocks(truth, scores):
        t, c, g = loss[:3]
        common = np.minimum(c, g)
        shared += int(common.sum())
        ft, fc = np.maximum(t - loss, 0), np.maximum(c - loss, 0)
        fields = (loss, ft, np.maximum(loss - t, 0), fc, np.maximum(loss - c, 0),
                  np.maximum(g - loss, 0), np.maximum(loss - g, 0),
                  np.minimum(ft, ft[1]), np.minimum(fc, fc[2]), np.maximum(common - loss, 0))
        for j, field in enumerate(fields):
            total[:, j] += field.sum(axis=(1, 2), dtype=np.int64)
        for j, (arm, ref) in enumerate(DIRECT):
            diff = loss[MODELS.index(ref)] - loss[MODELS.index(arm)]
            direct[j] += (np.maximum(diff, 0).sum(), np.maximum(-diff, 0).sum())
    positive = int(truth.sum())
    return dict(positive=positive, pairs=positive * (len(truth) - positive), shared_cg=shared / 2,
                arms={k: dict(zip(FIELDS, (row / 2).tolist(), strict=True))
                      for k, row in zip(MODELS, total, strict=True)},
                direct={f"{k}_vs_{ref}": dict(fixed=float(f/2), introduced=float(n/2))
                        for (k, ref), (f, n) in zip(DIRECT, direct, strict=True)})


def _sum_counts(rows):
    """Add only counts and loss masses. Fractions are computed after pooling."""
    result = {}
    for key, value in rows[0].items():
        parts = [r[key] for r in rows]
        result[key] = _sum_counts(parts) if isinstance(value, dict) else sum(parts)
    return result


def _fold(truth, supported, score, prob, missed):
    scores = np.stack([score[k] for k in MODELS])
    strata = {}
    for key, present in (("with_pair", True), ("without_pair", False)):
        # Only the positive side is stratified. All eligible negatives stay.
        keep = ~truth | (supported == present)
        strata[key] = _rank(truth[keep], scores[:, keep])
    result = _sum_counts(list(strata.values()))
    result.update(negative=int((~truth).sum()), shared_fn=int(missed.sum()))
    for k, arm in result["arms"].items():
        d = _decisions(truth, prob["C"], prob[k])
        arm.update(wins_vs_c=d["wins"], losses_vs_c=d["losses"], fp=d["fp"], fn=d["fn"],
                   recovered_shared_fn=int((prob[k][missed] > .5).sum()))
    for row in strata.values():
        row.pop("direct")
        row["c_loss"] = row["arms"]["C"]["loss"]
        row["g_loss"] = row["arms"]["G"]["loss"]
        row["arms"] = {k: {f: row["arms"][k][f] for f in
                           ("loss", "fixed_vs_c", "introduced_vs_c", "fixed_shared_cg")} for k in ARMS}
    result["positive_support"] = strata
    return result


def _finish(row):
    arms = row["arms"]
    c, g = arms["C"], arms["G"]
    for a in arms.values():
        for key in ("T", "C", "G"):
            if a["loss"] != arms[key]["loss"] - a["fixed_vs_" + key.lower()] + a["introduced_vs_" + key.lower()]:
                raise ValueError("Inconsistent trajectory pair accounting")
        if a["fp"] + a["fn"] != c["fp"] + c["fn"] - a["wins_vs_c"] + a["losses_vs_c"]:
            raise ValueError("Inconsistent trajectory decision accounting")
        for key, denominator in (("retained_c", c["fixed_vs_t"]), ("retained_g", g["fixed_vs_c"])):
            a[key + "_fraction"] = a[key] / denominator if denominator else None
    for k, ref in DIRECT:
        d = row["direct"][f"{k}_vs_{ref}"]
        if arms[k]["loss"] != arms[ref]["loss"] - d["fixed"] + d["introduced"]:
            raise ValueError("Inconsistent direct trajectory comparison")
    for cell in row["positive_support"].values():
        for a in cell["arms"].values():
            if a["loss"] != cell["c_loss"] - a["fixed_vs_c"] + a["introduced_vs_c"]:
                raise ValueError("Inconsistent positive-support accounting")
            mass = cell["shared_cg"]
            a["fixed_shared_cg_fraction"] = a["fixed_shared_cg"] / mass if mass else None


def analyze():
    records, counts = _records()
    y, fold = index()
    # This path validates the G and C shards and checks the coverage columns
    # against Gcount. No H measurements or fitting are required here.
    rate = order.additions()["G"][:, 93::9]
    if rate.shape != (len(y), 8) or ((rate < 0) | (rate > 1)).any():
        raise ValueError("Invalid G coverage")
    supported = (rate > 0).any(axis=1)
    rows = []
    for outer, expected in zip(FOLDS, counts, strict=True):
        ids = fold == outer
        row = _fold(*_inputs(y[ids], supported[ids], outer, records, expected))
        for k in MODELS:
            target = records[k][outer]["groups"]["MI_only"]
            if row["pairs"] != target["pairs"] or row["arms"][k]["loss"] != target["loss"]:
                raise ValueError(f"Registered MI pairs differ for {k}, fold {outer}")
        rows.append(row)
    total = _sum_counts(rows)
    for outer, row in zip(FOLDS, rows, strict=True):
        row["outer"] = outer
        _finish(row)
    _finish(total)
    return {
        "group": "MI_only", "models": list(MODELS), "shared_fn_models": list(SHARED_FN_MODELS),
        "definitions": {
            "loss": "Within-fold raw MI positive below negative costs 1, exact tie 0.5. "
                    "The total pools only within-fold counts.",
            "changes": "Fixed and introduced sum positive parts of reference minus arm loss "
                       "and the reverse on each pair. In X_vs_Y the reference is Y.",
            "retention": "Retained C and G sum the smaller repair on each pair for arm and C "
                         "versus T, and arm and G versus C, respectively. Fractions divide by "
                         "C and G repairs against those references. Empty denominators give null.",
            "positive_support": "The positive has at least one jointly valid same-beat G lead pair "
                                "or none. All MI_only negatives remain. Shared CG loss is the per-pair "
                                "minimum. Fixed shared CG counts only reductions below that minimum.",
            "decisions": "Strict p > 0.5. Wins and losses against C. Recovery uses the original "
                         "six-model shared misses, independently of G and all trajectory arms.",
        },
        "folds": rows, "total": total,
    }
