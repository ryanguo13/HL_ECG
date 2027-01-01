"""Execution and predeclared grouped-fit AC decision. Only AC is eligible."""

import argparse
import json

from threadpoolctl import threadpool_limits

from . import constraint, constraint_pairs, deploy, direction, repolarization
from .c_cube import publish
from .decide import assess
from .order_ledger import _read

NAMES = ("AC", "ACshift", "ACabs", "ACrms", "ACraw", "ACdiag", "ACcross", "ACoff")
CONTROLS = ("ACshift", "ACabs", "ACrms", "ACdiag", "ACoff")
ONLY_CONTROLS = ("ACshift", "ACdiag", "ACoff")
REFS = ("T", "K", "P")


def gate(data, cases):
    s, folds, fixed = data["summary"], data["folds"], data["matched_grid"]["mean"]
    a, p = s["AC"], s["P"]

    def lower(group, ref, *, equal=False):
        rates = cases["groups"][group]["mean_rate"]
        x, y = rates["AC"], rates[ref]
        return x is not None and y is not None and (x <= y if equal else x < y)

    def mi(ref):
        # All by-class entries are differences from the same T folds.
        return a["by_class"]["MI"] > s[ref]["by_class"]["MI"]

    checks = dict(
        macro=a["delta"] >= .001, folds=a["positive_folds"] >= 4,
        class_floor=min(a["by_class"].values()) >= -.002,
        mi_T=mi("T"), sttc_T=a["by_class"]["STTC"] > s["T"]["by_class"]["STTC"],
        mi_only_T=lower("MI_only", "T"), sttc_mi_T=lower("STTC_MI", "T"),
        macro_P=a["auroc"] >= p["auroc"] + .0001,
        folds_P=sum(r["macro"]["auroc"] > q["macro"]["auroc"] for r, q in
                    zip(folds["AC"], folds["P"], strict=True)) >= 3,
        mi_P=mi("P"), mi_K=mi("K"), mi_norm_P=lower("MI_norm", "P"),
        mi_only_P=lower("MI_only", "P", equal=True), sttc_mi_P=lower("STTC_MI", "P", equal=True))
    for name in CONTROLS:
        checks["macro_" + name] = a["auroc"] > s[name]["auroc"]
        checks["mi_" + name] = mi(name)
        checks["fixed_mi_" + name] = fixed["AC"]["MI"] > fixed[name]["MI"]
    for name in ONLY_CONTROLS:
        checks["mi_only_" + name] = lower("MI_only", name)
    return dict(checks=checks, pass_fit=all(checks.values()))


def _check(data):
    rows = data["folds"]
    old = _read("grouped_direction")["folds"]
    if set(rows) != set(REFS + NAMES) or any(rows[k] != old[k] for k in REFS):
        raise ValueError("AC fit references or arms changed")
    for a, prior in zip(rows["ACoff"], old["ABoff"], strict=True):
        if any(a[k] != prior[k] for k in ("fold", "chosen", "classes", "groups", "decisions")):
            raise ValueError("ACoff did not reproduce ABoff rankings and decisions")


def score():
    from . import cross_cases
    direction.locked()
    data = json.loads(json.dumps(assess(REFS + NAMES), allow_nan=False))
    _check(data)
    folds = data["folds"]
    data["matched_grid"] = constraint.fixed_grid(("K", "P", *NAMES))
    cases = cross_cases.audit(folds)
    data["decisions"] = {"AC": gate(data, cases)}
    pairs = constraint_pairs._audit(folds, ("T", "K"), ("P", *NAMES))
    publish("grouped_cross", data)
    publish("cross_cases", cases)
    publish("cross_pairs", pairs)
    for name, row in data["summary"].items():
        print(name, f"{row['auroc']:.9f}", [r["chosen"] for r in folds[name]])
    print("Unmet", [k for k, v in data["decisions"]["AC"]["checks"].items() if not v])


def locked():
    from . import cross_cases
    data, cases = _read("grouped_cross"), _read("cross_cases")
    _check(data)
    cross_cases.check_public(cases, data["folds"])
    if data["decisions"] != {"AC": gate(data, cases)}:
        raise ValueError("AC decision drift")
    repolarization._check_predictions(data["folds"], REFS + NAMES)
    return data["folds"]


def main(stage):
    from . import cross_design as design, cross_fit as fit
    if tuple(design.NAMES) != NAMES or tuple(fit.NAMES) != NAMES:
        raise ValueError("AC arm order changed")
    if stage == "fit":
        fit.run()
    elif stage == "score":
        score()
    elif stage == "replay":
        locked()
        publish("cross_replay", fit.run(replay=True))
    elif stage == "deploy":
        locked()
        sources = {name: design.source(name) for name in NAMES}
        publish("deploy_cross", deploy._audit("cross", sources=sources))
    else:
        raise ValueError("Unknown cross stage")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score", "replay", "deploy"))
    with threadpool_limits(1):
        main(parser.parse_args().stage)
