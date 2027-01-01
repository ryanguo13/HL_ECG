"""Fit-only Hloop to Irel decision changes and matched, outcome-selected examples."""

import json

import numpy as np
from threadpoolctl import threadpool_limits

from harness.metrics import SUPERCLASS_NAMES as CLASSES
from . import neighbors, nested, observe, repolarization
from .c_cube import publish
from .metrics import _groups
from .split import FOLDS, PRIVATE, PUBLIC

MODELS = ("Hloop", "Irel")
GROUPS = ("MI_only", "STTC_MI", "HYP_CD", "HYP_no_STTC")
REVIEW = {"MI_only": "losses", "STTC_MI": "wins"}
SIDES = {"positive": True, "negative": False}
STATES = ("wins", "losses", "both_wrong", "both_correct")


def _states(truth, before, after):
    a, b = (before > .5) != truth, (after > .5) != truth
    return dict(wins=a & ~b, losses=~a & b, both_wrong=a & b, both_correct=~a & ~b)


def _counts(labels, outputs, locks):
    """Check the two marginal confusion tables independently against the release."""
    groups = _groups(labels)
    masks = {k: (k, np.ones(len(labels), dtype=bool)) for k in CLASSES}
    masks.update({k: groups[k] for k in GROUPS})
    states = _states(labels, *(outputs[k]["prob"] for k in MODELS))
    counts, subsets = {}, {}
    for key, (target, mask) in masks.items():
        c = CLASSES.index(target)
        subsets[key] = {s: mask & a[:, c] for s, a in states.items()}
        row = {}
        for side, sign in SIDES.items():
            chosen = labels[:, c] == sign
            row[side] = {s: int((a & chosen).sum()) for s, a in subsets[key].items()}
            row[side]["n"] = int((mask & chosen).sum())
            for model, moved in zip(MODELS, ("wins", "losses")):
                ref = locks[model]["groups" if key in GROUPS else "classes"][key]
                errors = row[side][moved] + row[side]["both_wrong"]
                if row[side]["n"] != ref[side] or errors != ref["fn" if sign else "fp"]:
                    raise ValueError(f"Decision or support mismatch for {key}, {model}")
        counts[key] = row
    # Restricted counts intersect both eligibility masks on the original rows.
    overlap = {}
    for a, b in (("MI", "STTC"), ("MI_only", "STTC_MI")):
        overlap[a + "_x_" + b] = {
            i: {j: int((subsets[a][i] & subsets[b][j]).sum()) for j in STATES}
            for i in STATES}
    return dict(counts=counts, overlap=overlap), subsets


def _contrast(x, new, outputs, c, i, j):
    """Case minus control. The fixed intercept cancels separately in each arm."""
    delta, extra = x[i] - x[j], new[i] - new[j]
    h, r = (outputs[k] for k in MODELS)
    h_gap, r_gap = (float(out["scores"][i, c] - out["scores"][j, c]) for out in (h, r))
    w = r["coef"][:, c]
    old = float(delta @ w[:x.shape[1]])
    wave, product = np.split(extra, 2)
    a, b = np.split(w[x.shape[1]:], 2)
    wave_gap, product_gap = float(wave @ a), float(product @ b)
    if not np.allclose([h_gap, r_gap], [delta @ h["coef"][:, c], old + wave_gap + product_gap],
                       rtol=0, atol=1e-10):
        raise ValueError("Matched raw score gaps did not reconstruct")
    return dict(hloop=h_gap, irel=r_gap, old_change=old - h_gap,
                wave=wave_gap, product=product_gap,
                wave_rms=float(np.sqrt(np.mean(wave ** 2))),
                product_rms=float(np.sqrt(np.mean(product ** 2))))


def _matches(ids, labels, x, scale, new, outputs, subsets):
    rows = []

    def record(i):
        return dict(fit_index=int(ids[i]), **{
            k: {field: out[field][i].tolist() for field in ("scores", "prob")}
            for k, out in outputs.items()})

    for group, state in REVIEW.items():
        c = CLASSES.index(_groups(labels)[group][0])
        truth = labels[:, c]
        pools = {role: subsets[group]["both_correct"] & (truth == sign)
                 for role, sign in (("tp", True), ("tn", False))}
        for i in np.flatnonzero(subsets[group][state]):
            row = dict(group=group, side="positive" if truth[i] else "negative",
                       target=c, case=record(i))
            for role, pool in pools.items():
                j, distance = neighbors._nearest(x, scale, i, pool)
                row[role] = None if j is None else dict(
                    **record(j), distance=distance, gap=_contrast(x, new, outputs, c, i, j))
            rows.append(row)
    return rows


def _average(rows):
    """Do not publish a score, distance or feature contrast for a small cell."""
    if len(rows) < 5:
        return None
    return {k: round(float(np.mean([r[k] for r in rows])), 7) for k in rows[0]}


def _summarize(rows):
    def values(r, role):
        return {model + "_" + field: r[role][model][field][r["target"]]
                for model in MODELS for field in ("scores", "prob")}

    result = dict(n=len(rows), case=_average([values(r, "case") for r in rows]))
    for role in ("tp", "tn"):
        pairs = [r for r in rows if r[role] is not None]
        distinct = len({r[role]["fit_index"] for r in pairs})
        visible = pairs if distinct >= 5 else []
        result[role] = dict(n=len(pairs), distinct=distinct,
                            mean=_average([dict(**values(r, role), distance=r[role]["distance"])
                                           for r in visible]),
                            gap=_average([r[role]["gap"] for r in visible]))
    return result


def _sum(rows):
    if isinstance(rows[0], dict):
        return {k: _sum([r[k] for r in rows]) for k in rows[0]}
    return sum(rows)


def _fold(outer, y, fold, design, locks):
    ids = np.flatnonzero(fold == outer)
    train = observe.training_indices(fold, (outer,))
    t = nested.t_matrix((outer,), fold)
    if t.shape != (len(y), 1895) or not np.isfinite(t).all():
        raise ValueError("Invalid fold-local T observations")
    # The Irel prefix is checked against Hloop by repolarization.additions().
    h = design[:, :351]
    scale = np.concatenate([neighbors._scale(t[train]), neighbors._scale(h[train])])
    x = np.column_stack((t[ids], h[ids]))
    del t
    new = design[ids, 351:]
    outputs = {k: neighbors._read(k, outer, x, extra)
               for k, extra in zip(MODELS, (None, new))}
    labels = y[ids].astype(bool)
    counts, subsets = _counts(labels, outputs, locks)
    matches = _matches(ids, labels, x, scale, new, outputs, subsets)
    changes = {k: {s: ids[a].tolist() for s, a in states.items() if s != "both_correct"}
               for k, states in subsets.items()}
    return counts, dict(outer=outer, changes=changes, matches=matches)


def analyze():
    nested.verify_inputs()
    observe.verify_raw()
    repolarization._published()  # Includes Hloop, both Irel digests and all references.
    locks = json.loads((PUBLIC / "grouped_repolarization.json").read_bytes())["folds"]
    y, fold = observe.index()
    design = repolarization.additions()["Irel"]
    folds, details = [], []
    for outer in FOLDS:
        counts, audit = _fold(outer, y, fold, design, {k: locks[k][outer] for k in MODELS})
        folds.append(counts)
        details.append(audit)
    matches = [r for d in details for r in d["matches"]]
    summary = {k: {s: _summarize([r for r in matches if r["group"] == k and r["side"] == s])
                   for s in SIDES} for k in REVIEW}
    report = dict(
        models=list(MODELS), outer_order=list(FOLDS), folds=folds, total=_sum(folds),
        selection=REVIEW, matched=summary,
        definitions=dict(
            counts="Fit only. Strict p > 0.5. Positive wins/losses resolve/create a FN. Negative "
                   "wins/losses resolve/create a FP. Total sums rows over folds. Groups overlap.",
            groups="MI_only: MI alone versus non-NORM MI negatives. STTC_MI: STTC among MI. "
                   "HYP_CD and HYP_no_STTC: HYP among CD and among records without STTC.",
            overlap="Same records in both masks. Rows are MI outcomes and columns are STTC outcomes.",
            matched="Every selected transition vs nearest stable TP and TN in its group and held-out "
                    "fold. Both models must be correct on the control. RMS across T + Hloop (1895 + "
                    "351) scaled by outer training population SD, omitting constants. Ties use fit order. "
                    "Controls can recur. Outcome-selected descriptive examples only.",
            means="Target raw scores and calibrated probabilities. One vote per case or matched pair. "
                  "Fewer than five observations gives null. Distinct counts refer to control records.",
            gap="Case minus control. Irel raw gap = Hloop raw gap + old_change (refit shared columns) "
                "+ wave + product (Irel coefficient contributions). The two RMS values use differences "
                "in 144 bounded r and 144 bounded q*r observations respectively, before scaling."))
    return report, details


def main():
    with threadpool_limits(1):
        report, details = analyze()
    path = PRIVATE / "i_cases.json"
    text = json.dumps(details, separators=(",", ":"), allow_nan=False) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise ValueError("Existing private case audit changed")
    if not path.exists():
        path.write_text(text, encoding="utf-8", newline="\n")
    publish("i_cases", report)


if __name__ == "__main__":
    main()
