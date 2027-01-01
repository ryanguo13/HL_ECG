"""P. Registered fit-only tests of separating posterior mass from centered scatter."""

import argparse
import json

from threadpoolctl import threadpool_limits

from . import coherence, constraint, constraint_pairs, deploy, repolarization
from .c_cube import publish
from .decide import assess, decide
from .order_ledger import _read

REFS = ("T", "K")
CUTS = ("Pmass", "Pscatter")
CONTROLS = ("Pwhole", "Pshift", "Pmix", *CUTS, "PfullS", "Pecho")
NAMES = ("P", *CONTROLS, "Pwide", "Pzero")


def gate(data):
    """Only P can advance, conditional on the separate numerical release checks."""
    s, folds, fixed = data["summary"], data["folds"], data["matched_grid"]["mean"]
    p, k = s["P"], s["K"]
    checks = decide("C", {"C": p, "T": s["T"]})["checks"]

    def improves(group, baseline):
        a, b = (s[x]["groups"][group]["rate"] for x in ("P", baseline))
        return a is not None and b is not None and a < b

    checks.update(sttc_gain=p["by_class"]["STTC"] > 0, sttc_mi_vs_T=improves("STTC_MI", "T"),
                  macro_K=p["auroc"] > k["auroc"],
                  folds_K=sum(a["macro"]["auroc"] > b["macro"]["auroc"]
                              for a, b in zip(folds["P"], folds["K"], strict=True)) >= 3,
                  mi_only_vs_K=improves("MI_only", "K"), sttc_mi_vs_K=improves("STTC_MI", "K"),
                  cd_hyp_vs_K=sum(p["by_class"][c] - k["by_class"][c] for c in ("CD", "HYP")) > 0)
    for arm in CONTROLS:
        checks["selected_vs_" + arm] = p["auroc"] > s[arm]["auroc"]
        checks["fixed_vs_" + arm] = fixed["P"]["macro"] > fixed[arm]["macro"]
    return dict(checks=checks, pass_fit=all(checks.values()))


def _references():
    folds = constraint.published()["folds"]
    return {k: folds[k] for k in REFS}


def equivalent(folds, energy):
    for a, rows in (("Pzero", folds["K"]), ("Pmix", energy), ("Pwide", folds["P"])):
        for row, ref in zip(folds[a], rows, strict=True):
            if any(row[k] != ref[k] for k in ("fold", "chosen", "classes", "groups", "decisions")):
                raise ValueError("Equivalent control diverged: " + a)


def score():
    from .occupancy_cases import audit
    refs, energy = _references(), coherence.locked()["Oenergy"]
    # Lists match JSON even when the in-memory parameter grid contains tuples.
    data = json.loads(json.dumps(assess(REFS + NAMES), allow_nan=False))
    folds = data["folds"]
    if any(folds[k] != refs[k] for k in REFS):
        raise ValueError("Changed T/K folds")
    equivalent(folds, energy)
    data["matched_grid"] = constraint.fixed_grid(("K", *NAMES))
    data["decisions"] = {"P": gate(data)}
    pairs = constraint_pairs._audit(folds, REFS, NAMES)
    cases = audit(folds)
    publish("grouped_occupancy", data)
    publish("occupancy_pairs", pairs)
    publish("occupancy_cases", cases)
    for name, s in data["summary"].items():
        print(name, f"{s['auroc']:.9f}", [r["chosen"] for r in folds[name]])
    print("Unmet checks", [k for k, ok in data["decisions"]["P"]["checks"].items() if not ok])


def locked():
    data = _read("grouped_occupancy")
    folds = data["folds"]
    if (set(folds) != set(REFS + NAMES) or any(folds[k] != v for k, v in _references().items())
            or data["decisions"] != {"P": gate(data)}):
        raise ValueError("Changed P selection or references")
    equivalent(folds, coherence.locked()["Oenergy"])
    repolarization._check_predictions(folds, NAMES)
    return {k: folds[k] for k in NAMES}


def run(stage):
    if stage == "fit":
        from .occupancy_fit import fit
        _references()
        coherence.locked()
        fit()
    elif stage == "score":
        score()
    elif stage == "replay":
        from .occupancy_fit import replay
        publish("occupancy_replay", replay(locked()))
    elif stage == "deploy":
        from .occupancy_design import source
        locked()
        publish("deploy_occupancy", deploy._audit("occupancy", sources={k: source(k) for k in NAMES}))
    else:
        raise ValueError("Unknown fit-only stage")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score", "replay", "deploy"))
    stage = parser.parse_args().stage
    with threadpool_limits({"fit": 4, "replay": 3}.get(stage, 1)):
        run(stage)
