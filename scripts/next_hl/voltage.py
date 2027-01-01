"""Fit-only voltage identity and lead-location contrasts."""

import argparse
import json

from threadpoolctl import threadpool_limits

from . import constraint as c, constraint_pairs, deploy, repolarization
from .c_cube import publish
from .decide import assess, decide
from .morphology import GROUP, REFS, _greater
from .order_ledger import _read
from .voltage_design import NAMES, source


def _metrics(data):
    selected = {}
    for k, s in data["summary"].items():
        selected[k] = dict(macro=s["auroc"], HYP=s["by_class"]["HYP"],
                           **{g: s["groups"][g]["rate"] for g in (GROUP, "HYP_CD")})
    return dict(selected=selected, fixed=data["matched_grid"]["mean"])


def gate(data):
    summary, folds = data["summary"], data["folds"]
    n, t = summary["N"], summary["T"]
    checks = decide("C", {"C": n, "T": t})["checks"]
    checks.update(sttc_gain=n["by_class"]["STTC"] > 0,
                  sttc_mi=_greater(t["groups"]["STTC_MI"]["rate"], n["groups"]["STTC_MI"]["rate"]),
                  macro_K=n["auroc"] > summary["K"]["auroc"],
                  folds_K=sum(a["macro"]["auroc"] > b["macro"]["auroc"]
                              for a, b in zip(folds["N"], folds["K"], strict=True)) >= 3)
    for mode, metrics in _metrics(data).items():
        for k in ("K", "Nsort", "Nshift"):
            checks[f"{mode}_HYP_vs_{k}"] = _greater(metrics["N"]["HYP"], metrics[k]["HYP"])
            checks[f"{mode}_{GROUP}_vs_{k}"] = _greater(metrics[k][GROUP], metrics["N"][GROUP])
    return dict(checks=checks, pass_fit=all(checks.values()))


def effects(data):
    result = {}
    for mode, scores in _metrics(data).items():
        row = {}
        for key in ("macro", "HYP", GROUP, "HYP_CD"):
            a, b, c1, d = (scores[k][key] for k in ("N", "NS", "NC", "Nzero"))
            row[key] = (None if None in (a, b, c1, d)
                        else (a - b - c1 + d) * (-1 if key in c.GROUPS else 1))
        result[mode] = row
        result[mode + "_better_than_both_deletions"] = all(
            _greater(scores["N"]["HYP"], scores[k]["HYP"]) and _greater(scores[k][GROUP], scores["N"][GROUP])
            for k in ("NS", "NC"))
    old, new = (data["summary"][k]["groups"][GROUP] for k in ("K", "N"))
    result["threshold_improved"] = (new["fn"] < old["fn"]
                                    and new["fn"] + new["fp"] <= old["fn"] + old["fp"])
    return result


def _references():
    rows = c.published()["folds"]
    return {k: rows[k] for k in REFS}


def score():
    from .voltage_pairs import audit
    refs = _references()
    data = assess(REFS + NAMES)
    folds = data["folds"]
    if any(json.loads(json.dumps(folds[k])) != refs[k] for k in refs):
        raise ValueError("Changed T or K")
    data["matched_grid"] = c.fixed_grid(("K", *NAMES))
    data["decisions"] = {"N": gate(data)}
    data["effects"] = effects(data)
    pairs = constraint_pairs._audit(folds, REFS, NAMES)
    cases = audit(folds)
    publish("grouped_voltage", data)
    publish("voltage_pairs", pairs)
    publish("voltage_cases", cases)
    for name, s in data["summary"].items():
        print(name, f"{s['auroc']:.9f}", sorted(set(tuple(r["chosen"]) for r in folds[name])))
    print(data["decisions"])


def locked():
    data = _read("grouped_voltage")
    folds = data["folds"]
    if (set(folds) != set(REFS + NAMES) or any(folds[k] != ref for k, ref in _references().items())
            or data["decisions"] != {"N": gate(data)} or data["effects"] != effects(data)):
        raise ValueError("Changed voltage results")
    repolarization._check_predictions(folds, NAMES)
    return {name: folds[name] for name in NAMES}


def run(stage):
    if stage == "fit":
        from .voltage_fit import fit
        _references()
        fit()
    elif stage == "score":
        score()
    elif stage == "replay":
        from .voltage_fit import replay
        publish("voltage_replay", replay(locked()))
    elif stage == "deploy":
        locked()
        publish("deploy_voltage", deploy._audit("voltage", sources={k: source(k) for k in NAMES}))
    else:
        raise ValueError("Unknown fit-only stage")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score", "replay", "deploy"))
    with threadpool_limits(1):
        run(parser.parse_args().stage)
