"""Fit-only evaluation of G, its beat-shift control and the coverage control."""

import json

import numpy as np
from threadpoolctl import threadpool_limits

from . import blocks, nested, observe, verify
from .c_cube import locked_rows, publish
from .decide import assess, decide
from .split import FOLDS, PUBLIC

NAMES = blocks.VARIANTS["G"]
OUTPUTS = NAMES + tuple(k + "_joint" for k in NAMES)


def check_design(design, reference):
    for name in NAMES:
        z = design[name]
        if (z.shape != (len(reference), blocks.WIDTH[name]) or not np.isfinite(z).all()
                or not np.array_equal(z[:, :93], reference)):
            raise ValueError("Changed C measurements in " + name)
    if not np.array_equal(design["Gcount"][:, 93:], design["G"][:, 93::9]):
        raise ValueError("Coverage control does not match G")


def additions():
    data = blocks.load_blocks(["G", "C"])
    check_design(data, data["C"])
    return {k: data[k] for k in NAMES}


def fit_design(names, load_design):
    """Run the registered grid on a new C extension, preserving all reference arms."""
    if set(names) & {"T", "C", "C0", "C_joint", "C0_joint"}:
        raise ValueError("Reference arm in new experiment")
    nested.audit_heads()
    nested.verify_inputs()
    observe.verify_raw()
    locked_rows()
    y, fold = observe.index()
    design = load_design()
    if set(design) != set(names):
        raise ValueError("Unexpected design columns")
    for held in nested.PARTS:
        nested.run_partition(held, y, fold, design, names)
        print("Solved", observe.token(held), flush=True)
    for name in names:
        for outer in FOLDS:
            for fixed in (False, True):
                nested.finalize(name, outer, fold, y, fixed)


def fit():
    fit_design(NAMES, additions)


def contrast(summary, suffix=""):
    """Positive means better for all metrics. The class deltas already share T."""
    g = summary["G" + suffix]
    result = {}
    for arm in ("C", "Gshift", "Gcount"):
        ref = summary[arm + suffix]
        rates = [r["groups"]["MI_only"]["rate"] for r in (ref, g)]
        result[arm + suffix] = dict(
            macro=g["auroc"] - ref["auroc"], mi=g["by_class"]["MI"] - ref["by_class"]["MI"],
            target=None if None in rates else rates[0] - rates[1])
    return result


def gate(summary):
    checks = decide("C", {"C": summary["G"], "T": summary["T"]})["checks"]
    for ref, deltas in contrast(summary).items():
        for key, value in deltas.items():
            if key != "macro" or ref == "C":
                checks[key + "_vs_" + ref] = value is not None and value > 0.
    return dict(checks=checks, pass_fit=all(checks.values()))


def score():
    old = locked_rows()
    data = assess(("T", "C", "C_joint") + OUTPUTS)
    for name in ("T", "C", "C_joint"):
        if json.loads(json.dumps(data["folds"][name])) != old["folds"][name]:
            raise ValueError("Reference predictions or scores changed")
    summary = data["summary"]
    data["decisions"] = {"G": gate(summary)}
    data["contrasts"] = {"selected": contrast(summary), "joint": contrast(summary, "_joint")}
    publish("grouped_order", data)
    for k, s in summary.items():
        print(k, f"{s['auroc']:.8f}", f"{s['delta']:+.8f}", s["positive_folds"],
              f"{s['by_class']['MI']:+.8f}", f"{s['groups']['MI_only']['rate']:.8f}")
    print(data["decisions"])


def replay():
    rows = json.loads((PUBLIC / "grouped_order.json").read_bytes())["folds"]
    report = verify.replay({k: rows[k] for k in OUTPUTS}, additions())
    publish("order_replay", report)


def pairs():
    from .order_pairs import analyze
    publish("order_pairs", analyze())


if __name__ == "__main__":
    import argparse
    stages = {"fit": fit, "score": score, "replay": replay, "pairs": pairs}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=stages)
    stage = parser.parse_args().stage
    with threadpool_limits({"fit": 4, "replay": 3}.get(stage, 1)):
        stages[stage]()
