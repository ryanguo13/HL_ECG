"""AP candidate and controls. Only the original grouped fit may enter this stage."""

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from . import constraint, constraint_pairs, cross, deploy, repolarization, warp
from .c_cube import publish
from .decide import assess
from .order_ledger import _read
from .overlap import _loss_blocks
from .split import FOLDS
from .orientation import _support, target_mean

REFS = ("T", "K", "P", "AC")
NAMES = ("AP", "APabs", "APsort", "APbase", "APq", "APr", "APoff")
CONTROLS = ("APabs", "APsort", "APbase", "APoff")
STTC_CONTROLS = ("APbase", "APoff")
CLOSED = ("NORM", "MI", "CD")


def gate(data, cases):
    s, folds, grid = data["summary"], data["folds"], data["matched_grid"]["mean"]
    a = s["AP"]
    by = a["by_class"]  # All are paired differences from the same T, not absolute AUROCs.

    def improves(group, ref, *, allow_equal=False):
        rates = cases["groups"].get(group, {}).get("mean_rate", {})
        x, y = rates.get("AP"), rates.get(ref)
        return x is not None and y is not None and (x <= y if allow_equal else x < y)

    checks = dict(
        support="HYP_no_STTC" in cases["groups"] and _support(cases["groups"]),
        macro_T=a["delta"] >= .001, folds_T=a["positive_folds"] >= 4,
        class_floor=min(by.values()) >= -.002,
        mi_T=by["MI"] > s["T"]["by_class"]["MI"], sttc_T=by["STTC"] > s["T"]["by_class"]["STTC"],
        mi_only_T=improves("MI_only", "T"), sttc_mi_T=improves("STTC_MI", "T"),
        mi_P=by["MI"] > s["P"]["by_class"]["MI"], mi_K=by["MI"] > s["K"]["by_class"]["MI"])
    # APbase occupies AL's slot after checking its predictions and paired outcomes.
    for label, ref in (("AC", "AC"), ("AL", "APbase")):
        old = s[ref]["by_class"]
        checks["macro_" + label] = a["auroc"] >= s[ref]["auroc"] + .0001
        checks["folds_" + label] = sum(
            r["macro"]["auroc"] > q["macro"]["auroc"]
            for r, q in zip(folds["AP"], folds[ref], strict=True)) >= 3
        checks["mi_" + label] = by["MI"] >= old["MI"]
        checks["mi_only_" + label] = improves("MI_only", ref, allow_equal=True)
        checks["mi_norm_" + label] = improves("MI_norm", ref, allow_equal=True)
        checks["sttc_" + label] = by["STTC"] > old["STTC"]
        checks["sttc_mi_" + label] = improves("STTC_MI", ref)
        checks["hyp_" + label] = by["HYP"] >= old["HYP"]
        checks["hyp_no_sttc_" + label] = improves("HYP_no_STTC", ref, allow_equal=True)
    for name in CONTROLS:
        checks["macro_" + name] = a["auroc"] > s[name]["auroc"]
        checks["sttc_hyp_" + name] = target_mean(by) > target_mean(s[name]["by_class"])
        checks["fixed_sttc_hyp_" + name] = target_mean(grid["AP"]) > target_mean(grid[name])
    for name in STTC_CONTROLS:
        checks["sttc_mi_" + name] = improves("STTC_MI", name)
    return dict(checks=checks, pass_fit=all(checks.values()))


def _check(data):
    rows = data["folds"]
    old = _read("grouped_cross")["folds"]
    previous = _read("grouped_warp")
    if (set(rows) != set(REFS + NAMES) or any(rows[k] != old[k] for k in REFS)
            or any([r["fold"] for r in rr] != list(FOLDS) for rr in rows.values())):
        raise ValueError("Different AP references, arms or folds")
    for i, ac in enumerate(rows["AC"]):
        off = rows["APoff"][i]
        if any(off[k] != ac[k] for k in ("chosen", "classes", "groups", "decisions")):
            raise ValueError("APoff differs from AC in ranking or decisions")
        if any(rows["APbase"][i][k] != previous["folds"]["AL"][i][k]
               for k in ("chosen", "classes", "groups", "decisions")):
            raise ValueError("APbase differs from AL in ranking or decisions")
        for name in NAMES:
            row = rows[name][i]
            if row["chosen"] == ac["chosen"] and any(
                    row["classes"][k] != ac["classes"][k] for k in CLOSED):
                raise ValueError("AP closed output changed at the same selected grid")
    if "matched_grid" in data:
        grid = data["matched_grid"]
        if grid["folds"]["APbase"] != previous["matched_grid"]["folds"]["AL"]:
            raise ValueError("APbase differs from AL at fixed grid")
        if grid["grid"] != [10, 10]:
            raise ValueError("Expected fixed AP grid (10,10)")
        for name in NAMES:
            for row, ac in zip(grid["folds"][name], grid["folds"]["AC"], strict=True):
                keys = tuple(ac) if name == "APoff" else CLOSED
                if any(row[k] != ac[k] for k in keys):
                    raise ValueError("AP changed a fixed-grid reference output")


def _same_scores(folds):
    """A tiny score difference must not hide a changed pair, tie or p > .5 decision."""
    prior = warp.locked()
    y, fold = constraint_pairs.index()
    for ref, name in (("AL", "APbase"), ("AC", "APoff")):
        locked = {ref: prior[ref], name: folds[name]}
        for i in FOLDS:
            labels = y[fold == i].astype(bool)
            raw, prob = constraint_pairs._load(tuple(locked), i, labels.shape, locked)
            if (any(np.max(np.abs(v[0] - v[1])) >= 2e-10 for v in (raw, prob))
                    or not np.array_equal(prob[0] > .5, prob[1] > .5)):
                raise ValueError(f"{name} differs from {ref} on held-out predictions")
            for j, truth in enumerate(labels.T):
                if any(not np.array_equal(cost[0], cost[1])
                       for _, cost in _loss_blocks(truth, raw[:, :, j])):
                    raise ValueError(f"{name} differs from {ref} on the same pairs")


def score():
    from . import allocation_cases as cases
    cross.locked()
    data = json.loads(json.dumps(assess(REFS + NAMES), allow_nan=False))
    data["matched_grid"] = constraint.fixed_grid(("K", "P", "AC", *NAMES))
    _check(data)
    folds = data["folds"]
    _same_scores(folds)
    joint = cases.audit(folds)
    data["decisions"] = {"AP": gate(data, joint)}
    pairs = constraint_pairs._audit(folds, ("T", "K"), ("P", "AC", *NAMES))
    publish("grouped_allocation", data)
    publish("allocation_cases", joint)
    publish("allocation_pairs", pairs)
    for name, row in data["summary"].items():
        print(name, f"{row['auroc']:.9f}", [r["chosen"] for r in folds[name]])
    print("Unmet", [k for k, v in data["decisions"]["AP"]["checks"].items() if not v])


def locked():
    from . import allocation_cases
    data, cases = _read("grouped_allocation"), _read("allocation_cases")
    _check(data)
    allocation_cases.check_public(cases, data["folds"])
    if data["decisions"] != {"AP": gate(data, cases)}:
        raise ValueError("AP decision drift")
    repolarization._check_predictions(data["folds"], REFS + NAMES)
    _same_scores(data["folds"])
    return data["folds"]


def main(stage):
    from . import allocation_design as design, allocation_fit as fit
    if tuple(design.NAMES) != NAMES or tuple(fit.NAMES) != NAMES:
        raise ValueError("AP arm order changed")
    if stage == "fit":
        fit.run()
    elif stage == "score":
        score()
    elif stage == "replay":
        locked()
        publish("allocation_replay", fit.run(replay=True))
    elif stage == "deploy":
        locked()
        sources = {name: design.source(name) for name in NAMES}
        publish("deploy_allocation", deploy._audit("allocation", sources=sources))
    else:
        raise ValueError("Unknown AP stage")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score", "replay", "deploy"))
    with threadpool_limits(1):
        main(parser.parse_args().stage)
