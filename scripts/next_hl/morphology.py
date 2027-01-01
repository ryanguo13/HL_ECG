"""Gen-7 fit-only HYP morphology experiment. No development-set stage."""

import argparse
import json

from threadpoolctl import threadpool_limits

from . import blocks, constraint as c, constraint_pairs, deploy, repolarization
from .c_cube import publish
from .decide import assess, decide
from .morphology_basis import NAMES
from .order_ledger import _read

REFS = ("T", "K")
CONTROLS = ("K", "Mshift", "Mlow", "Mdrop")
GROUP = "HYP_no_STTC"


def _greater(value, base):
    return value is not None and base is not None and value > base


def _measures(summary):
    """Use changes from T for class AUROC, levels for macro and subgroup AUROC."""
    def convert(s):
        groups = {g: s["groups"][g]["rate"] for g in c.GROUPS}
        return dict(macro=s["auroc"], HYP=s["by_class"]["HYP"], **groups)
    return {k: convert(summary[k]) for k in ("K", *NAMES)}


def gate(data):
    s, folds = data["summary"], data["folds"]
    m, t = s["M"], s["T"]
    checks = decide("C", {"C": m, "T": t})["checks"]
    improved = sum(a["macro"]["auroc"] > b["macro"]["auroc"]
                   for a, b in zip(folds["M"], folds["K"], strict=True))
    checks.update(sttc_gain=m["by_class"]["STTC"] > 0,
                  sttc_mi=_greater(t["groups"]["STTC_MI"]["rate"], m["groups"]["STTC_MI"]["rate"]),
                  macro_K=m["auroc"] > s["K"]["auroc"], folds_K=improved >= 3)
    for mode, scores in (("selected", _measures(s)), ("fixed", data["matched_grid"]["mean"])):
        for ref in CONTROLS:
            checks[f"{mode}_HYP_vs_{ref}"] = _greater(scores["M"]["HYP"], scores[ref]["HYP"])
            checks[f"{mode}_{GROUP}_vs_{ref}"] = _greater(scores[ref][GROUP], scores["M"][GROUP])
    return dict(checks=checks, pass_fit=all(checks.values()))


def effects(data):
    result = {}
    for mode, scores in (("selected", _measures(data["summary"])), ("fixed", data["matched_grid"]["mean"])):
        row = {}
        for key in ("macro", "HYP", GROUP, "HYP_CD"):
            a, b, c1, d = (scores[k][key] for k in ("Mpruned", "M", "Mlow", "Mopen"))
            row[key] = (None if None in (a, b, c1, d)
                        else (a - b - c1 + d) * (-1 if key in c.GROUPS else 1))
        result[mode] = row
    old, new = (data["summary"][k]["groups"][GROUP] for k in ("K", "M"))
    result["threshold_improved"] = (new["fn"] < old["fn"]
                                    and new["fn"] + new["fp"] <= old["fn"] + old["fp"])
    return result


def _references():
    rows = c.published()["folds"]
    return {k: rows[k] for k in REFS}


def score():
    from .morphology_cases import audit
    refs = _references()
    data = assess(REFS + NAMES)
    folds = data["folds"]
    if any(json.loads(json.dumps(folds[k])) != refs[k] for k in refs):
        raise ValueError("Changed T or K")
    data["matched_grid"] = c.fixed_grid(("K", *NAMES))
    data["decisions"] = {"M": gate(data)}
    data["effects"] = effects(data)
    pairs = constraint_pairs._audit(folds, REFS, NAMES)
    cases = audit(folds)
    publish("grouped_morphology", data)
    publish("morphology_pairs", pairs)
    publish("morphology_cases", cases)
    for name, s in data["summary"].items():
        print(name, f"{s['auroc']:.9f}", [r["chosen"] for r in folds[name]])
    print(data["decisions"], data["effects"])


def locked():
    data = _read("grouped_morphology")
    folds = data["folds"]
    if (set(folds) != set(REFS + NAMES) or any(folds[k] != ref for k, ref in _references().items())
            or data["decisions"] != {"M": gate(data)} or data["effects"] != effects(data)):
        raise ValueError("Changed morphology results")
    repolarization._check_predictions(folds, NAMES)
    return {name: folds[name] for name in NAMES}


def run(stage):
    if stage == "fit":
        from .morphology_fit import fit
        _references()
        fit()
    elif stage == "score":
        score()
    elif stage == "replay":
        from .morphology_fit import replay
        publish("morphology_replay", replay(locked()))
    elif stage == "deploy":
        locked()
        source = blocks.inference("Irel")
        sources = dict.fromkeys(NAMES, source)
        publish("deploy_morphology", deploy._audit("morphology", sources=sources))
    else:
        raise ValueError("Unknown fit-only stage")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score", "replay", "deploy"))
    with threadpool_limits(1):
        run(parser.parse_args().stage)
