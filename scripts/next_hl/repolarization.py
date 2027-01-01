"""Evaluate the two repolarization candidates on the locked fit partitions."""

import json

import numpy as np
from threadpoolctl import threadpool_limits

from . import blocks, order, trajectory, verify
from .c_cube import publish
from .decide import assess, decide, prediction
from .split import FOLDS, PUBLIC

NAMES = ("Iwave", "Isort", "Irel", "Iamp")
OUTPUTS = NAMES + tuple(k + "_joint" for k in NAMES)
CONTROLS = {"Iwave": ("Hloop", "Isort"), "Irel": ("Hloop", "Iwave", "Iamp")}


def _check_predictions(rows, names):
    for name in names:
        for i, row in zip(FOLDS, rows[name], strict=True):
            saved = json.loads(json.dumps(prediction(name, i)[2]))
            if row["fold"] != i or any(row[key] != value for key, value in saved.items()):
                raise ValueError("Prediction or selection changed for " + name)


def references():
    prior = trajectory.references()  # Checks the original T, C, C_joint and G.
    rows = json.loads((PUBLIC / "grouped_trajectory.json").read_bytes())["folds"]
    if any(rows[k] != values for k, values in prior.items()):
        raise ValueError("Changed trajectory references")
    names = ("Hloop", "Hloop_joint")
    _check_predictions(rows, names)
    return {**prior, **{k: rows[k] for k in names}}


def check_design(design, hloop):
    if hloop.ndim != 2 or hloop.shape[1] != 351 or not np.isfinite(hloop).all():
        raise ValueError("Invalid Hloop reference")
    for name in NAMES:
        z = design[name]
        width = 351 + (144 if name in ("Iwave", "Isort") else 288)
        if (z.shape != (len(hloop), width) or not np.isfinite(z).all()
                or not np.array_equal(z[:, :351], hloop)):
            raise ValueError("Invalid Hloop prefix or measurements in " + name)
    for name in ("Irel", "Iamp"):
        if not np.array_equal(design[name][:, 351:495], design["Iwave"][:, 351:]):
            raise ValueError("Iwave measurements changed in " + name)


def additions():
    if blocks.VARIANTS["I"] != NAMES:
        raise ValueError("Changed repolarization branch order")
    data = blocks.load_blocks(["I", "H", "C"])
    trajectory.check_design(data, data["C"])
    check_design(data, data["Hloop"])
    if any(data[name].shape[1] != blocks.WIDTH[name] for name in NAMES):
        raise ValueError("Invalid registered width")
    return {k: data[k] for k in NAMES}


def fit():
    references()
    order.fit_design(NAMES, additions)


def _target_gain(ref, candidate):
    before, after = (s["groups"]["STTC_MI"]["rate"] for s in (ref, candidate))
    return None if before is None or after is None else before - after


def contrasts(summary, name, suffix=""):
    """Positive means better. Target is the STTC inversion rate among MI records."""
    candidate = summary[name + suffix]
    result = {}
    for control in CONTROLS[name]:
        ref = summary[control + suffix]
        result[control + suffix] = dict(
            macro=candidate["auroc"] - ref["auroc"],
            sttc=candidate["by_class"]["STTC"] - ref["by_class"]["STTC"],
            target=_target_gain(ref, candidate))
    return result


def gate(summary, name):
    candidate, t = summary[name], summary["T"]
    # The C checks include MI AUROC and MI_only ranking in addition to the common floor.
    checks = decide("C", {"C": candidate, "T": t})["checks"]
    gain = _target_gain(t, candidate)
    checks.update(sttc_gain=candidate["by_class"]["STTC"] > 0,
                  sttc_mi_vs_T=gain is not None and gain > 0)
    for ref, measures in contrasts(summary, name).items():
        checks.update({k + "_vs_" + ref: v is not None and v > 0 for k, v in measures.items()})
    return dict(checks=checks, pass_fit=all(checks.values()))


def _check_rows(rows, refs):
    if set(rows) != set(refs) | set(OUTPUTS):
        raise ValueError("Incomplete repolarization evaluation")
    for name, reference in refs.items():
        if json.loads(json.dumps(rows[name])) != reference:
            raise ValueError("Baseline no longer reproduces " + name)


def score():
    refs = references()
    data = assess(tuple(refs) + OUTPUTS)
    _check_rows(data["folds"], refs)
    summary = data["summary"]
    data["decisions"] = {k: gate(summary, k) for k in CONTROLS}
    data["contrasts"] = {k + suffix: contrasts(summary, k, suffix)
                         for k in CONTROLS for suffix in ("", "_joint")}
    publish("grouped_repolarization", data)
    for k, s in summary.items():
        print(k, f"{s['auroc']:.8f}", f"{s['delta']:+.8f}", s["positive_folds"],
              f"{s['by_class']['MI']:+.8f}", f"{s['by_class']['STTC']:+.8f}",
              s["groups"]["MI_only"]["rate"], s["groups"]["STTC_MI"]["rate"])
    print(data["decisions"])


def _published():
    rows = json.loads((PUBLIC / "grouped_repolarization.json").read_bytes())["folds"]
    _check_rows(rows, references())
    _check_predictions(rows, OUTPUTS)
    return {k: rows[k] for k in OUTPUTS}


def replay():
    publish("repolarization_replay", verify.replay(_published(), additions()))


def pairs():
    from .repolarization_pairs import analyze
    _published()
    publish("repolarization_pairs", analyze())


if __name__ == "__main__":
    import argparse
    stages = {"fit": fit, "score": score, "replay": replay, "pairs": pairs}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=stages)
    stage = parser.parse_args().stage
    with threadpool_limits({"fit": 4, "replay": 3}.get(stage, 1)):
        stages[stage]()
