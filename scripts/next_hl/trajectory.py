"""Continuous QRS phase and swept-area hypotheses on the locked fit partitions."""

import json

import numpy as np
from threadpoolctl import threadpool_limits

from . import blocks, order, verify
from .c_cube import locked_rows, publish
from .decide import assess, decide, prediction
from .split import FOLDS, PUBLIC

NAMES = blocks.VARIANTS["H"]
OUTPUTS = NAMES + tuple(k + "_joint" for k in NAMES)
CONTROLS = {"Hphase": ("C", "Hsort"), "Hloop": ("C", "Hphase", "Habs")}


def references():
    old = locked_rows()["folds"]
    g = json.loads((PUBLIC / "grouped_order.json").read_bytes())["folds"]["G"]
    for i in FOLDS:
        if any(g[i][k] != v for k, v in json.loads(json.dumps(prediction("G", i)[2])).items()):
            raise ValueError("G reference changed")
    return {"T": old["T"], "C": old["C"], "C_joint": old["C_joint"], "G": g}


def check_design(design, c):
    for name in NAMES:
        z = design[name]
        if (z.shape != (len(c), blocks.WIDTH[name]) or not np.isfinite(z).all()
                or not np.array_equal(z[:, :93], c)):
            raise ValueError("Mismatched C prefix or invalid " + name)
    phase = design["Hphase"]
    for name in ("Hloop", "Habs"):
        if not np.array_equal(design[name][:, :phase.shape[1]], phase):
            raise ValueError("Phase changed between area controls")
    # The median of signed areas can have either sign. Its magnitude cannot
    # exceed the median of the total absolute area on these same beats.
    if np.any(np.abs(design["Hloop"][:, 285:]) > design["Habs"][:, 285:] + 1e-12):
        raise ValueError("Invalid area pair")


def additions():
    data = blocks.load_blocks(["H", "C"])
    check_design(data, data["C"])
    return {k: data[k] for k in NAMES}


def fit():
    references()
    order.fit_design(NAMES, additions)


def contrasts(summary, name, suffix=""):
    candidate = summary[name + suffix]
    out = {}
    for control in CONTROLS[name]:
        ref = summary[control + suffix]
        rates = [s["groups"]["MI_only"]["rate"] for s in (ref, candidate)]
        out[control + suffix] = {
            "macro": candidate["auroc"] - ref["auroc"],
            "mi": candidate["by_class"]["MI"] - ref["by_class"]["MI"],
            "target": None if None in rates else rates[0] - rates[1],
        }
    return out


def gate(summary, name):
    checks = decide("C", {"C": summary[name], "T": summary["T"]})["checks"]
    for ref, measures in contrasts(summary, name).items():
        checks.update({k + "_vs_" + ref: v is not None and v > 0. for k, v in measures.items()})
    return dict(checks=checks, pass_fit=all(checks.values()))


def score():
    refs = references()
    data = assess(tuple(refs) + OUTPUTS)
    for name, rows in refs.items():
        if json.loads(json.dumps(data["folds"][name])) != rows:
            raise ValueError("Baseline no longer reproduces " + name)
    summary = data["summary"]
    data["decisions"] = {k: gate(summary, k) for k in CONTROLS}
    data["contrasts"] = {k + suffix: contrasts(summary, k, suffix)
                         for k in CONTROLS for suffix in ("", "_joint")}
    publish("grouped_trajectory", data)
    for k, s in summary.items():
        print(k, f"{s['auroc']:.8f}", f"{s['delta']:+.8f}", s["positive_folds"],
              f"{s['by_class']['MI']:+.8f}", f"{s['groups']['MI_only']['rate']:.8f}")
    print(data["decisions"])


def replay():
    rows = json.loads((PUBLIC / "grouped_trajectory.json").read_bytes())["folds"]
    publish("trajectory_replay", verify.replay({k: rows[k] for k in OUTPUTS}, additions()))


def pairs():
    from .trajectory_pairs import analyze
    publish("trajectory_pairs", analyze())


if __name__ == "__main__":
    import argparse
    stages = {"fit": fit, "score": score, "replay": replay, "pairs": pairs}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=stages)
    stage = parser.parse_args().stage
    with threadpool_limits({"fit": 4, "replay": 3}.get(stage, 1)):
        stages[stage]()
