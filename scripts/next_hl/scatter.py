"""AK candidate and controls. Only the original grouped fit may enter this stage."""

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from . import constraint, constraint_pairs, cross, deploy, repolarization, transfer
from .c_cube import publish
from .decide import assess
from .order_ledger import _read
from .split import FOLDS
from .orientation import _support, target_mean

REFS = ("T", "K", "P", "AC")
NAMES = ("AK", "AKshift", "AKdiag", "AKsame", "AKq", "AKr", "AKoff")
CONTROLS = ("AKshift", "AKdiag", "AKsame", "AKoff")
STTC_CONTROLS = ("AKsame", "AKoff")
CLOSED = ("NORM", "MI", "CD")


def gate(data, cases):
    s, folds, grid = data["summary"], data["folds"], data["matched_grid"]["mean"]
    a, ac = s["AK"], s["AC"]
    by = a["by_class"]  # All are paired differences from the same T, not absolute AUROCs.

    def improves(group, ref, *, allow_equal=False):
        rates = cases["groups"].get(group, {}).get("mean_rate", {})
        x, y = rates.get("AK"), rates.get(ref)
        return x is not None and y is not None and (x <= y if allow_equal else x < y)

    checks = dict(
        support="HYP_no_STTC" in cases["groups"] and _support(cases["groups"]),
        macro_T=a["delta"] >= .001, folds_T=a["positive_folds"] >= 4,
        class_floor=min(by.values()) >= -.002,
        mi_T=by["MI"] > s["T"]["by_class"]["MI"], sttc_T=by["STTC"] > s["T"]["by_class"]["STTC"],
        mi_only_T=improves("MI_only", "T"), sttc_mi_T=improves("STTC_MI", "T"),
        macro_AC=a["auroc"] >= ac["auroc"] + .0001,
        folds_AC=sum(r["macro"]["auroc"] > q["macro"]["auroc"] for r, q in
                     zip(folds["AK"], folds["AC"], strict=True)) >= 3,
        mi_AC=by["MI"] >= ac["by_class"]["MI"], mi_P=by["MI"] > s["P"]["by_class"]["MI"],
        mi_K=by["MI"] > s["K"]["by_class"]["MI"],
        mi_only_AC=improves("MI_only", "AC", allow_equal=True),
        mi_norm_AC=improves("MI_norm", "AC", allow_equal=True),
        sttc_AC=by["STTC"] > ac["by_class"]["STTC"], sttc_mi_AC=improves("STTC_MI", "AC"),
        hyp_AC=by["HYP"] >= ac["by_class"]["HYP"],
        hyp_no_sttc_AC=improves("HYP_no_STTC", "AC", allow_equal=True))
    for name in CONTROLS:
        checks["macro_" + name] = a["auroc"] > s[name]["auroc"]
        checks["sttc_hyp_" + name] = target_mean(by) > target_mean(s[name]["by_class"])
        checks["fixed_sttc_hyp_" + name] = target_mean(grid["AK"]) > target_mean(grid[name])
    for name in STTC_CONTROLS:
        checks["sttc_mi_" + name] = improves("STTC_MI", name)
    return dict(checks=checks, pass_fit=all(checks.values()))


def _check(data):
    rows = data["folds"]
    old = _read("grouped_cross")["folds"]
    previous = _read("grouped_transfer")
    if (set(rows) != set(REFS + NAMES) or any(rows[k] != old[k] for k in REFS)
            or any([r["fold"] for r in rr] != list(FOLDS) for rr in rows.values())):
        raise ValueError("Different AK references, arms or folds")
    for i, ac in enumerate(rows["AC"]):
        off = rows["AKoff"][i]
        if any(off[k] != ac[k] for k in ("chosen", "classes", "groups", "decisions")):
            raise ValueError("AKoff differs from AC in ranking or decisions")
        if any(rows["AKsame"][i][k] != previous["folds"]["AG"][i][k]
               for k in ("chosen", "classes", "groups", "decisions")):
            raise ValueError("AKsame differs from AG in ranking or decisions")
        for name in NAMES:
            row = rows[name][i]
            if row["chosen"] == ac["chosen"] and any(
                    row["classes"][k] != ac["classes"][k] for k in CLOSED):
                raise ValueError("AK closed output changed at the same selected grid")
    if "matched_grid" in data:
        grid = data["matched_grid"]
        if grid["folds"]["AKsame"] != previous["matched_grid"]["folds"]["AG"]:
            raise ValueError("AKsame differs from AG at fixed grid")
        if grid["grid"] != [10, 10]:
            raise ValueError("Expected fixed AK grid (10,10)")
        for name in NAMES:
            for row, ac in zip(grid["folds"][name], grid["folds"]["AC"], strict=True):
                keys = tuple(ac) if name == "AKoff" else CLOSED
                if any(row[k] != ac[k] for k in keys):
                    raise ValueError("AK changed a fixed-grid reference output")


def _same_scores(folds):
    prior = transfer.locked()
    locked = {"AG": prior["AG"], "AKsame": folds["AKsame"]}
    y, fold = constraint_pairs.index()
    for i in FOLDS:
        for values in constraint_pairs._load(tuple(locked), i, y[fold == i].shape, locked):
            if np.max(np.abs(values[0]-values[1])) >= 2e-10:
                raise ValueError("AKsame differs from AG on held-out predictions")


def score():
    from . import scatter_cases as cases
    cross.locked()
    data = json.loads(json.dumps(assess(REFS + NAMES), allow_nan=False))
    data["matched_grid"] = constraint.fixed_grid(("K", "P", "AC", *NAMES))
    _check(data)
    folds = data["folds"]
    _same_scores(folds)
    joint = cases.audit(folds)
    data["decisions"] = {"AK": gate(data, joint)}
    pairs = constraint_pairs._audit(folds, ("T", "K"), ("P", "AC", *NAMES))
    publish("grouped_scatter", data)
    publish("scatter_cases", joint)
    publish("scatter_pairs", pairs)
    for name, row in data["summary"].items():
        print(name, f"{row['auroc']:.9f}", [r["chosen"] for r in folds[name]])
    print("Unmet", [k for k, v in data["decisions"]["AK"]["checks"].items() if not v])


def locked():
    from . import scatter_cases
    data, cases = _read("grouped_scatter"), _read("scatter_cases")
    _check(data)
    scatter_cases.check_public(cases, data["folds"])
    if data["decisions"] != {"AK": gate(data, cases)}:
        raise ValueError("AK decision drift")
    repolarization._check_predictions(data["folds"], REFS + NAMES)
    _same_scores(data["folds"])
    return data["folds"]


def main(stage):
    from . import scatter_design as design, scatter_fit as fit
    if tuple(design.NAMES) != NAMES or tuple(fit.NAMES) != NAMES:
        raise ValueError("AK arm order changed")
    if stage == "fit":
        fit.run()
    elif stage == "score":
        score()
    elif stage == "replay":
        locked()
        publish("scatter_replay", fit.run(replay=True))
    elif stage == "deploy":
        locked()
        sources = {name: design.source(name) for name in NAMES}
        publish("deploy_scatter", deploy._audit("scatter", sources=sources))
    else:
        raise ValueError("Unknown AK stage")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score", "replay", "deploy"))
    with threadpool_limits(1):
        main(parser.parse_args().stage)
