"""V, registered grouped-fit tests of conditional scatter against the same strip's background."""

import argparse
import json

from threadpoolctl import threadpool_limits

from . import constraint, constraint_pairs, deploy, occupancy, repolarization
from .c_cube import publish
from .decide import assess, decide
from .order_ledger import _read

REFS = ("T", "K", "P")
CUTS = ("Vfull", "VnoR", "VnoD")
NAMES = ("V", "Vshift", "Vraw", "Vcat", "Vdup", *CUTS)
WIDTHS = dict(zip(NAMES, (816, 816, 816, 816, 816, 408, 792, 432), strict=True))


def gate(data, cases):
    """Only V may qualify. The public release also requires numerical and CPU checks."""
    s, folds = data["summary"], data["folds"]
    v, p = s["V"], s["P"]
    fixed = data["matched_grid"]["mean"]
    checks = decide("C", {"C": v, "T": s["T"]})["checks"]
    st, ref = (s[k]["groups"]["STTC_MI"]["rate"] for k in ("V", "T"))
    norm, baseline = (cases["mi_norm_rate"][k] for k in ("V", "P"))
    checks.update(
        sttc_gain=v["by_class"]["STTC"] > 0,
        sttc_mi_vs_T=st is not None and ref is not None and st < ref,
        macro_P=v["auroc"] >= p["auroc"] + .0001,
        folds_P=sum(a["macro"]["auroc"] > b["macro"]["auroc"]
                    for a, b in zip(folds["V"], folds["P"], strict=True)) >= 3,
        mi_P=v["by_class"]["MI"] > p["by_class"]["MI"],
        mi_K=v["by_class"]["MI"] > s["K"]["by_class"]["MI"],
        mi_norm_P=norm is not None and baseline is not None and norm < baseline)
    for key in ("MI_only", "STTC_MI"):
        a, b = (row["groups"][key]["rate"] for row in (v, p))
        checks[key + "_P"] = a is not None and b is not None and a <= b
    for arm in NAMES[1:]:
        checks["selected_vs_" + arm] = v["auroc"] > s[arm]["auroc"]
        if arm not in ("VnoR", "VnoD"):
            checks["fixed_vs_" + arm] = fixed["V"]["macro"] > fixed[arm]["macro"]
    return dict(checks=checks, pass_fit=all(checks.values()))


def _references():
    refs = constraint.published()["folds"]
    prior = occupancy.locked()
    return {"T": refs["T"], "K": refs["K"], "P": prior["P"]}, prior["Pwhole"]


def equivalent(folds, whole):
    for row, ref in zip(folds["Vfull"], whole, strict=True):
        if any(row[k] != ref[k] for k in ("fold", "chosen", "classes", "groups", "decisions")):
            raise ValueError("Vfull diverged from Pwhole")


def score():
    from .enrichment_cases import audit, check_public
    refs, whole = _references()
    data = json.loads(json.dumps(assess(REFS + NAMES), allow_nan=False))
    folds = data["folds"]
    if any(folds[k] != refs[k] for k in REFS):
        raise ValueError("T, K or P reference drift")
    equivalent(folds, whole)
    data["matched_grid"] = constraint.fixed_grid(("K", "P", *NAMES))
    cases = audit(folds)
    check_public(cases, folds)
    data["decisions"] = {"V": gate(data, cases)}
    pairs = constraint_pairs._audit(folds, ("T", "K"), ("P", *NAMES))
    publish("grouped_enrichment", data)
    publish("enrichment_cases", cases)
    publish("enrichment_pairs", pairs)
    for name, row in data["summary"].items():
        print(name, f"{row['auroc']:.9f}", [r["chosen"] for r in folds[name]])
    print("Unmet checks", [k for k, ok in data["decisions"]["V"]["checks"].items() if not ok])


def locked():
    refs, whole = _references()
    data = _read("grouped_enrichment")
    folds = data["folds"]
    if (set(folds) != set(REFS + NAMES) or any(folds[k] != refs[k] for k in REFS)
            or data["decisions"] != {"V": gate(data, _read("enrichment_cases"))}):
        raise ValueError("Changed V decision or references")
    equivalent(folds, whole)
    repolarization._check_predictions(folds, NAMES)
    return {k: folds[k] for k in NAMES}


def run(stage):
    if stage == "fit":
        from .enrichment_fit import fit
        _references()
        fit()
    elif stage == "score":
        score()
    elif stage == "replay":
        from .enrichment_fit import replay
        publish("enrichment_replay", replay(locked()))
    elif stage == "deploy":
        from .enrichment_design import source
        locked()
        publish("deploy_enrichment", deploy._audit("enrichment", sources={k: source(k) for k in NAMES}))
    else:
        raise ValueError("Unknown fit-only stage")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score", "replay", "deploy"))
    stage = parser.parse_args().stage
    with threadpool_limits({"fit": 4, "replay": 3}.get(stage, 1)):
        run(stage)
