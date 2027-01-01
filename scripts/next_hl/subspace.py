"""Fit-only AA decision. No deployment outside grouped fit."""

import argparse
import json

from threadpoolctl import threadpool_limits

from . import constraint, constraint_pairs, deploy, enrichment, enrichment_design, occupancy, repolarization
from .c_cube import publish
from .decide import assess, decide
from .order_ledger import _read
from .subspace_fit import NAMES, run


REFS = ("T", "K", "P")
CONTROLS = ("AAlow", "AAperm", "AAopen")


def gate(data, cases):
    s, folds, fixed = data["summary"], data["folds"], data["matched_grid"]["mean"]
    a, p = s["AA"], s["P"]
    checks = decide("C", {"C": a, "T": s["T"]})["checks"]
    groups = cases["groups"]

    def lower(group, other, *, equal=False):
        rates = groups[group]["mean_rate"]
        x, y = rates["AA"], rates[other]
        return x is not None and y is not None and (x <= y if equal else x < y)

    def mi(other):
        return a["by_class"]["MI"] > s[other]["by_class"]["MI"]

    checks.update(sttc_gain=a["by_class"]["STTC"] > 0, sttc_mi_vs_T=lower("STTC_MI", "T"),
                  macro_P=a["auroc"] >= p["auroc"] + .0001,
                  folds_P=sum(r["macro"]["auroc"] > q["macro"]["auroc"] for r, q in
                              zip(folds["AA"], folds["P"], strict=True)) >= 3,
                  mi_P=mi("P"), mi_K=mi("K"), mi_norm_P=lower("MI_norm", "P"),
                  mi_only_P=lower("MI_only", "P", equal=True), sttc_mi_P=lower("STTC_MI", "P", equal=True),
                  mi_only_open=lower("MI_only", "AAopen"),
                  mi0_benefit=mi("AAmi0") or lower("MI_only", "AAmi0"))
    for name in (*CONTROLS, "AAall", "AAoff"):
        checks["macro_" + name] = a["auroc"] > s[name]["auroc"]
    for name in CONTROLS:
        checks["mi_" + name] = mi(name)
        checks["fixed_mi_" + name] = fixed["AA"]["MI"] > fixed[name]["MI"]
    return dict(checks=checks, pass_fit=all(checks.values()),
                hyp_negative_improved=lower("MI_only_HYP_neg", "AAopen"))


def _check(data):
    previous = _read("grouped_occupancy")["folds"]
    rows = data["folds"]
    if any(rows[k] != previous[k] for k in REFS):
        raise ValueError("T/K/P reference drift")
    old = _read("grouped_enrichment")["folds"]
    for arm, name in (("AAoff", "Vfull"), ("AAopen", "Vraw")):
        for row, ref in zip(rows[arm], old[name], strict=True):
            if any(row[k] != ref[k] for k in ("fold", "chosen", "classes", "groups", "decisions")):
                raise ValueError("AA reference ranking or decision mismatch: " + name)


def score():
    from . import subspace_cases
    enrichment.locked()
    occupancy.locked()
    data = json.loads(json.dumps(assess(REFS + NAMES), allow_nan=False))
    _check(data)
    folds = data["folds"]
    data["matched_grid"] = constraint.fixed_grid(("K", "P", *NAMES))
    cases = subspace_cases.audit(folds)
    subspace_cases.check_public(cases, folds)
    data["decisions"] = {"AA": gate(data, cases)}
    pairs = constraint_pairs._audit(folds, ("T", "K"), ("P", *NAMES))
    publish("grouped_subspace", data)
    publish("subspace_cases", cases)
    publish("subspace_pairs", pairs)
    for name, row in data["summary"].items():
        print(name, f"{row['auroc']:.9f}", [r["chosen"] for r in folds[name]])
    print("Unmet", [k for k, v in data["decisions"]["AA"]["checks"].items() if not v])


def locked():
    data = _read("grouped_subspace")
    _check(data)
    if data["decisions"] != {"AA": gate(data, _read("subspace_cases"))}:
        raise ValueError("Changed AA decision")
    repolarization._check_predictions(data["folds"], REFS + NAMES)
    return data["folds"]


def main(stage):
    if stage == "fit":
        run()
    elif stage == "score":
        score()
    elif stage == "replay":
        locked()
        publish("subspace_replay", run(replay=True))
    elif stage == "deploy":
        locked()
        # The constraints are compiled into the original-unit weights. Even
        # AAoff runs the identical feature path and stores its zero rows.
        source = enrichment_design.source("Vraw")
        publish("deploy_subspace", deploy._audit("subspace", sources=dict.fromkeys(NAMES, source)))
    else:
        raise ValueError("Unknown grouped-fit stage")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score", "replay", "deploy"))
    with threadpool_limits(1):
        main(parser.parse_args().stage)
