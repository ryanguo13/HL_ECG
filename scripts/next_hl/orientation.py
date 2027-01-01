"""AE candidate and controls. Only the original grouped fit may enter this stage."""

import argparse
import json

from threadpoolctl import threadpool_limits

from . import constraint, constraint_pairs, cross, deploy, repolarization
from .c_cube import publish
from .decide import assess
from .order_ledger import _read
from .split import FOLDS

REFS = ("T", "K", "P", "AC")
NAMES = ("AE", "AEamp", "AEsort", "AEpool", "AEsym", "AEskew", "AEoff")
CONTROLS = ("AEamp", "AEsort", "AEoff")
STTC_CONTROLS = ONLY_CONTROLS = ("AEamp", "AEoff")
CLOSED = ("NORM", "MI", "CD")


def target_mean(classes):
    return (classes["STTC"] + classes["HYP"]) / 2


def _support(groups):
    for name in ("MI_only", "STTC_MI", "MI_norm"):
        if name not in groups:
            return False
    for panel in groups.values():
        rows = panel["folds"]
        if (len(rows) != len(FOLDS) or any(r["outer"] != i or min(r["positive"], r["negative"]) <= 0
                or r["positive"] * r["negative"] != r["pairs"] for i, r in zip(FOLDS, rows, strict=True))
                or any(x is None for x in panel["mean_rate"].values())):
            return False
    return True


def gate(data, cases):
    s, folds, grid = data["summary"], data["folds"], data["matched_grid"]["mean"]
    a, ac = s["AE"], s["AC"]
    by = a["by_class"]  # All are paired differences from the same T, not absolute AUROCs.

    def improves(group, ref, *, allow_equal=False):
        rates = cases["groups"][group]["mean_rate"]
        x, y = rates["AE"], rates[ref]
        return x is not None and y is not None and (x <= y if allow_equal else x < y)

    checks = dict(
        support=_support(cases["groups"]),
        macro_T=a["delta"] >= .001, folds_T=a["positive_folds"] >= 4,
        class_floor=min(by.values()) >= -.002,
        mi_T=by["MI"] > s["T"]["by_class"]["MI"], sttc_T=by["STTC"] > s["T"]["by_class"]["STTC"],
        mi_only_T=improves("MI_only", "T"), sttc_mi_T=improves("STTC_MI", "T"),
        macro_AC=a["auroc"] >= ac["auroc"] + .0001,
        folds_AC=sum(r["macro"]["auroc"] > q["macro"]["auroc"] for r, q in
                     zip(folds["AE"], folds["AC"], strict=True)) >= 3,
        mi_AC=by["MI"] >= ac["by_class"]["MI"], mi_P=by["MI"] > s["P"]["by_class"]["MI"],
        mi_K=by["MI"] > s["K"]["by_class"]["MI"],
        mi_only_AC=improves("MI_only", "AC", allow_equal=True),
        mi_norm_AC=improves("MI_norm", "AC", allow_equal=True),
        sttc_AC=by["STTC"] > ac["by_class"]["STTC"], sttc_mi_AC=improves("STTC_MI", "AC"),
        hyp_AC=by["HYP"] >= ac["by_class"]["HYP"])
    for name in CONTROLS:
        checks["macro_" + name] = a["auroc"] > s[name]["auroc"]
        checks["sttc_hyp_" + name] = target_mean(by) > target_mean(s[name]["by_class"])
        checks["fixed_sttc_hyp_" + name] = target_mean(grid["AE"]) > target_mean(grid[name])
    for name in STTC_CONTROLS:
        checks["sttc_mi_" + name] = improves("STTC_MI", name)
    return dict(checks=checks, pass_fit=all(checks.values()))


def _check(data):
    rows = data["folds"]
    old = _read("grouped_cross")["folds"]
    if (set(rows) != set(REFS + NAMES) or any(rows[k] != old[k] for k in REFS)
            or any([r["fold"] for r in rr] != list(FOLDS) for rr in rows.values())):
        raise ValueError("Different AE references, arms or folds")
    for i, ac in enumerate(rows["AC"]):
        off = rows["AEoff"][i]
        if any(off[k] != ac[k] for k in ("chosen", "classes", "groups", "decisions")):
            raise ValueError("AEoff differs from AC in ranking or decisions")
        for name in NAMES:
            row = rows[name][i]
            if row["chosen"] == ac["chosen"] and any(
                    row["classes"][k] != ac["classes"][k] for k in CLOSED):
                raise ValueError("AE closed output changed at the same selected grid")
    if "matched_grid" in data:
        grid = data["matched_grid"]
        if grid["grid"] != [10, 10]:
            raise ValueError("Expected fixed AE grid (10,10)")
        for name in NAMES:
            for row, ac in zip(grid["folds"][name], grid["folds"]["AC"], strict=True):
                keys = tuple(ac) if name == "AEoff" else CLOSED
                if any(row[k] != ac[k] for k in keys):
                    raise ValueError("AE changed a fixed-grid reference output")


def score():
    from . import orientation_cases as cases
    cross.locked()
    data = json.loads(json.dumps(assess(REFS + NAMES), allow_nan=False))
    data["matched_grid"] = constraint.fixed_grid(("K", "P", "AC", *NAMES))
    _check(data)
    folds = data["folds"]
    joint = cases.audit(folds)
    data["decisions"] = {"AE": gate(data, joint)}
    pairs = constraint_pairs._audit(folds, ("T", "K"), ("P", "AC", *NAMES))
    publish("grouped_orientation", data)
    publish("orientation_cases", joint)
    publish("orientation_pairs", pairs)
    for name, row in data["summary"].items():
        print(name, f"{row['auroc']:.9f}", [r["chosen"] for r in folds[name]])
    print("Unmet", [k for k, v in data["decisions"]["AE"]["checks"].items() if not v])


def locked():
    from . import orientation_cases
    data, cases = _read("grouped_orientation"), _read("orientation_cases")
    _check(data)
    orientation_cases.check_public(cases, data["folds"])
    if data["decisions"] != {"AE": gate(data, cases)}:
        raise ValueError("AE decision drift")
    repolarization._check_predictions(data["folds"], REFS + NAMES)
    return data["folds"]


def main(stage):
    from . import orientation_design as design, orientation_fit as fit
    if tuple(design.NAMES) != NAMES or tuple(fit.NAMES) != NAMES:
        raise ValueError("AE arm order changed")
    if stage == "fit":
        fit.run()
    elif stage == "score":
        score()
    elif stage == "replay":
        locked()
        publish("orientation_replay", fit.run(replay=True))
    elif stage == "deploy":
        locked()
        sources = {name: design.source(name) for name in NAMES}
        publish("deploy_orientation", deploy._audit("orientation", sources=sources))
    else:
        raise ValueError("Unknown AE stage")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score", "replay", "deploy"))
    with threadpool_limits(1):
        main(parser.parse_args().stage)
