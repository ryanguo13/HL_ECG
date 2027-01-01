"""AG candidate and controls. Only the original grouped fit may enter this stage."""

import argparse
import json

from threadpoolctl import threadpool_limits

from . import constraint, constraint_pairs, cross, deploy, repolarization
from .c_cube import publish
from .decide import assess
from .order_ledger import _read
from .split import FOLDS
from .orientation import _support, target_mean

REFS = ("T", "K", "P", "AC")
NAMES = ("AG", "AGturn", "AGiso", "AGrank", "AGq", "AGr", "AGoff")
CONTROLS = ("AGturn", "AGiso", "AGoff")
STTC_CONTROLS = ("AGiso", "AGoff")
CLOSED = ("NORM", "MI", "CD")


def gate(data, cases):
    s, folds, grid = data["summary"], data["folds"], data["matched_grid"]["mean"]
    a, ac = s["AG"], s["AC"]
    by = a["by_class"]  # All are paired differences from the same T, not absolute AUROCs.

    def improves(group, ref, *, allow_equal=False):
        rates = cases["groups"][group]["mean_rate"]
        x, y = rates["AG"], rates[ref]
        return x is not None and y is not None and (x <= y if allow_equal else x < y)

    checks = dict(
        support="HYP_no_STTC" in cases["groups"] and _support(cases["groups"]),
        macro_T=a["delta"] >= .001, folds_T=a["positive_folds"] >= 4,
        class_floor=min(by.values()) >= -.002,
        mi_T=by["MI"] > s["T"]["by_class"]["MI"], sttc_T=by["STTC"] > s["T"]["by_class"]["STTC"],
        mi_only_T=improves("MI_only", "T"), sttc_mi_T=improves("STTC_MI", "T"),
        macro_AC=a["auroc"] >= ac["auroc"] + .0001,
        folds_AC=sum(r["macro"]["auroc"] > q["macro"]["auroc"] for r, q in
                     zip(folds["AG"], folds["AC"], strict=True)) >= 3,
        mi_AC=by["MI"] >= ac["by_class"]["MI"], mi_P=by["MI"] > s["P"]["by_class"]["MI"],
        mi_K=by["MI"] > s["K"]["by_class"]["MI"],
        mi_only_AC=improves("MI_only", "AC", allow_equal=True),
        mi_norm_AC=improves("MI_norm", "AC", allow_equal=True),
        sttc_AC=by["STTC"] > ac["by_class"]["STTC"], sttc_mi_AC=improves("STTC_MI", "AC"),
        hyp_AC=by["HYP"] >= ac["by_class"]["HYP"])
    for name in CONTROLS:
        checks["macro_" + name] = a["auroc"] > s[name]["auroc"]
        checks["sttc_hyp_" + name] = target_mean(by) > target_mean(s[name]["by_class"])
        checks["fixed_sttc_hyp_" + name] = target_mean(grid["AG"]) > target_mean(grid[name])
    for name in STTC_CONTROLS:
        checks["sttc_mi_" + name] = improves("STTC_MI", name)
    return dict(checks=checks, pass_fit=all(checks.values()))


def _check(data):
    rows = data["folds"]
    old = _read("grouped_cross")["folds"]
    if (set(rows) != set(REFS + NAMES) or any(rows[k] != old[k] for k in REFS)
            or any([r["fold"] for r in rr] != list(FOLDS) for rr in rows.values())):
        raise ValueError("Different AG references, arms or folds")
    for i, ac in enumerate(rows["AC"]):
        off = rows["AGoff"][i]
        if any(off[k] != ac[k] for k in ("chosen", "classes", "groups", "decisions")):
            raise ValueError("AGoff differs from AC in ranking or decisions")
        for name in NAMES:
            row = rows[name][i]
            if row["chosen"] == ac["chosen"] and any(
                    row["classes"][k] != ac["classes"][k] for k in CLOSED):
                raise ValueError("AG closed output changed at the same selected grid")
    if "matched_grid" in data:
        grid = data["matched_grid"]
        if grid["grid"] != [10, 10]:
            raise ValueError("Expected fixed AG grid (10,10)")
        for name in NAMES:
            for row, ac in zip(grid["folds"][name], grid["folds"]["AC"], strict=True):
                keys = tuple(ac) if name == "AGoff" else CLOSED
                if any(row[k] != ac[k] for k in keys):
                    raise ValueError("AG changed a fixed-grid reference output")


def score():
    from . import transfer_cases as cases
    cross.locked()
    data = json.loads(json.dumps(assess(REFS + NAMES), allow_nan=False))
    data["matched_grid"] = constraint.fixed_grid(("K", "P", "AC", *NAMES))
    _check(data)
    folds = data["folds"]
    joint = cases.audit(folds)
    data["decisions"] = {"AG": gate(data, joint)}
    pairs = constraint_pairs._audit(folds, ("T", "K"), ("P", "AC", *NAMES))
    publish("grouped_transfer", data)
    publish("transfer_cases", joint)
    publish("transfer_pairs", pairs)
    for name, row in data["summary"].items():
        print(name, f"{row['auroc']:.9f}", [r["chosen"] for r in folds[name]])
    print("Unmet", [k for k, v in data["decisions"]["AG"]["checks"].items() if not v])


def locked():
    from . import transfer_cases
    data, cases = _read("grouped_transfer"), _read("transfer_cases")
    _check(data)
    transfer_cases.check_public(cases, data["folds"])
    if data["decisions"] != {"AG": gate(data, cases)}:
        raise ValueError("AG decision drift")
    repolarization._check_predictions(data["folds"], REFS + NAMES)
    return data["folds"]


def main(stage):
    from . import transfer_design as design, transfer_fit as fit
    if tuple(design.NAMES) != NAMES or tuple(fit.NAMES) != NAMES:
        raise ValueError("AG arm order changed")
    if stage == "fit":
        fit.run()
    elif stage == "score":
        score()
    elif stage == "replay":
        locked()
        publish("transfer_replay", fit.run(replay=True))
    elif stage == "deploy":
        locked()
        sources = {name: design.source(name) for name in NAMES}
        publish("deploy_transfer", deploy._audit("transfer", sources=sources))
    else:
        raise ValueError("Unknown AG stage")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score", "replay", "deploy"))
    with threadpool_limits(1):
        main(parser.parse_args().stage)
