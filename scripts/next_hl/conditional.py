"""Registered AD decision on the original grouped fit only."""

import argparse
import json

from threadpoolctl import threadpool_limits

from . import constraint, constraint_pairs, cross, deploy, repolarization
from .c_cube import publish
from .decide import assess
from .order_ledger import _read

REFS = ("T", "K", "P", "AC")
NAMES = ("AD", "ADshift", "ADdup", "ADmean", "ADcov", "ADnoD", "ADoff")
CONTROLS = ("ADshift", "ADdup", "ADmean", "ADcov", "ADoff")
ONLY_CONTROLS = ("ADshift", "ADcov")


def gate(data, cases):
    s, folds, grid = data["summary"], data["folds"], data["matched_grid"]["mean"]
    a = s["AD"]
    ac = s["AC"]

    def improves(group, ref, *, allow_equal=False):
        rates = cases["groups"][group]["mean_rate"]
        x, y = rates["AD"], rates[ref]
        return x is not None and y is not None and (x <= y if allow_equal else x < y)

    def better_mi(ref):
        return a["by_class"]["MI"] > s[ref]["by_class"]["MI"]

    tests = dict(
        macro_T=a["delta"] >= .001, folds_T=a["positive_folds"] >= 4,
        class_floor=min(a["by_class"].values()) >= -.002,
        mi_T=better_mi("T"), sttc_T=a["by_class"]["STTC"] > s["T"]["by_class"]["STTC"],
        mi_only_T=improves("MI_only", "T"), sttc_mi_T=improves("STTC_MI", "T"),
        macro_AC=a["auroc"] >= ac["auroc"] + .0001,
        folds_AC=sum(r["macro"]["auroc"] > q["macro"]["auroc"] for r, q in
                     zip(folds["AD"], folds["AC"], strict=True)) >= 3,
        mi_AC=better_mi("AC"), mi_P=better_mi("P"), mi_K=better_mi("K"),
        mi_only_AC=improves("MI_only", "AC"), mi_norm_AC=improves("MI_norm", "AC", allow_equal=True),
        sttc_mi_AC=improves("STTC_MI", "AC", allow_equal=True),
        sttc_AC=a["by_class"]["STTC"] >= ac["by_class"]["STTC"])
    for name in CONTROLS:
        tests["macro_" + name] = a["auroc"] > s[name]["auroc"]
        tests["mi_" + name] = better_mi(name)
        tests["fixed_mi_" + name] = grid["AD"]["MI"] > grid[name]["MI"]
    for name in ONLY_CONTROLS:
        tests["mi_only_" + name] = improves("MI_only", name)
    return dict(checks=tests, pass_fit=all(tests.values()))


def _check(data):
    rows = data["folds"]
    old = _read("grouped_cross")["folds"]
    if set(rows) != set(REFS + NAMES) or any(rows[k] != old[k] for k in REFS):
        raise ValueError("Different AD references or arms")
    for name, ref in (("ADdup", "AC"), ("ADoff", "ACoff")):
        for now, prior in zip(rows[name], old[ref], strict=True):
            if any(now[k] != prior[k] for k in ("fold", "chosen", "classes", "groups", "decisions")):
                raise ValueError(name + " differs from " + ref + " in ranking or decisions")


def score():
    from . import conditional_cases as cases
    cross.locked()
    data = json.loads(json.dumps(assess(REFS + NAMES), allow_nan=False))
    _check(data)
    folds = data["folds"]
    data["matched_grid"] = constraint.fixed_grid(("K", "P", "AC", *NAMES))
    joint = cases.audit(folds)
    data["decisions"] = {"AD": gate(data, joint)}
    pairs = constraint_pairs._audit(folds, ("T", "K"), ("P", "AC", *NAMES))
    publish("grouped_conditional", data)
    publish("conditional_cases", joint)
    publish("conditional_pairs", pairs)
    for name, row in data["summary"].items():
        print(name, f"{row['auroc']:.9f}", [r["chosen"] for r in folds[name]])
    print("Unmet", [k for k, v in data["decisions"]["AD"]["checks"].items() if not v])


def locked():
    from . import conditional_cases
    data, cases = _read("grouped_conditional"), _read("conditional_cases")
    _check(data)
    conditional_cases.check_public(cases, data["folds"])
    if data["decisions"] != {"AD": gate(data, cases)}:
        raise ValueError("AD decision drift")
    repolarization._check_predictions(data["folds"], REFS + NAMES)
    return data["folds"]


def main(stage):
    from . import conditional_design as design, conditional_fit as fit
    if tuple(design.NAMES) != NAMES or tuple(fit.NAMES) != NAMES:
        raise ValueError("AD arm order changed")
    if stage == "fit":
        fit.run()
    elif stage == "score":
        score()
    elif stage == "replay":
        locked()
        publish("conditional_replay", fit.run(replay=True))
    elif stage == "deploy":
        locked()
        sources = {name: design.source(name) for name in NAMES}
        publish("deploy_conditional", deploy._audit("conditional", sources=sources))
    else:
        raise ValueError("Unknown AD stage")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score", "replay", "deploy"))
    with threadpool_limits(1):
        main(parser.parse_args().stage)
