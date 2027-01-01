"""Fit-only ablation of local versus distant precordial coefficient sharing."""

import argparse
import json

from threadpoolctl import threadpool_limits

from . import constraint as c, constraint_pairs, deploy, nested, observe
from .c_cube import publish
from .decide import assess
from .order_ledger import _read
from .spatial_design import NAMES, source, transform
from .split import FOLDS

REFS = ("T", "K", "Kpruned")


def references():
    rows = c.published()["folds"]
    deletion = _read("grouped_constraint_pruned")
    if deletion["winner"] != "K":
        raise ValueError("Unexpected reference")
    result = {"T": rows["T"], "K": rows["K"], "Kpruned": deletion["folds"]["Kpruned"]}
    c.repolarization._check_predictions(result, REFS)
    return result


def inputs():
    references()
    z = c.audited_inputs(False)
    return {k: transform(k, z) for k in NAMES}


def fit():
    blocks = inputs()
    y, fold = observe.index()
    for held in observe.PARTS:
        for name in NAMES:
            c.partition(held, y, fold, blocks[name], (name,))
        print("Spatial partition", observe.token(held), flush=True)
    for name in NAMES:
        for outer in FOLDS:
            nested.finalize(name, outer, fold, y)


def effects(measures):
    """One common orientation. Higher is better in all four measures."""
    changes = {}
    for key in ("macro", "STTC", "MI_only", "STTC_MI"):
        def value(name):
            v = measures[name][key]
            if v is None:
                raise ValueError("No support for a required comparison")
            return 1 - v if key in ("MI_only", "STTC_MI") else v

        change = {k: value(k) - value("K") for k in NAMES}
        change["interaction"] = change["Lboth"] - change["Lwave"] - change["Lprod"]
        change["local_minus_far"] = value("Lboth") - value("Lfar")
        change["local_minus_pruned"] = value("Lboth") - value("Kpruned")
        changes[key] = change
    return changes


def comparisons(data, pairs):
    measures = {}
    for k in ("K", "Kpruned", *NAMES):
        s = data["summary"][k]
        measures[k] = dict(macro=s["auroc"], STTC=s["by_class"]["STTC"],
                           **{g: s["groups"][g]["rate"] for g in ("MI_only", "STTC_MI")})
    selected, fixed = effects(measures), effects(data["matched_grid"]["mean"])
    fraction = pairs["groups"]["STTC_MI"]["total"]["arms"]["Lboth"]["vs"]["K"]["retained_over_T_fraction"]
    local = all(e[key]["local_minus_far"] > 0 for e in (selected, fixed)
                for key in ("macro", "STTC", "STTC_MI"))
    retained = (fraction is not None and fraction >= .90 and all(
        selected[key]["local_minus_pruned"] > 0 for key in ("macro", "STTC_MI")))
    return dict(selected=selected, fixed=fixed, retained_fraction=fraction,
                local_supported=local, main_benefit_retained=retained)


def score():
    refs = references()
    data = assess(REFS + NAMES)
    if any(json.loads(json.dumps(data["folds"][k])) != ref for k, ref in refs.items()):
        raise ValueError("Baseline drift")
    data["matched_grid"] = c.fixed_grid(("K", "Kpruned", *NAMES), invariant_reference="K")
    pairs = constraint_pairs._audit(data["folds"], ("T", "K"), NAMES)
    data["contrasts"] = comparisons(data, pairs)
    publish("grouped_spatial", data)
    publish("spatial_pairs", pairs)
    for name, s in data["summary"].items():
        print(name, f"{s['auroc']:.8f}", f"{s['groups']['STTC_MI']['rate']:.8f}")
    print("Mechanism checks:", data["contrasts"]["local_supported"], data["contrasts"]["main_benefit_retained"])


def locked():
    data = _read("grouped_spatial")
    rows = data["folds"]
    if (any(rows[k] != ref for k, ref in references().items())
            or data["contrasts"] != comparisons(data, _read("spatial_pairs"))):
        raise ValueError("Spatial summary changed")
    c.repolarization._check_predictions(rows, NAMES)
    return {k: rows[k] for k in NAMES}


def replay():
    publish("spatial_replay", c.replay(locked(), inputs()))


def deployment():
    locked()
    publish("deploy_spatial", deploy._audit("spatial", sources={k: source(k) for k in NAMES}))


if __name__ == "__main__":
    actions = {"fit": fit, "score": score, "replay": replay, "deploy": deployment}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=actions)
    stage = parser.parse_args().stage
    with threadpool_limits({"fit": 4, "replay": 3}.get(stage, 1)):
        actions[stage]()
