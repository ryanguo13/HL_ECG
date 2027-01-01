"""Remove only the product block of the unique eligible fit winner."""

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from . import constraint as c, constraint_ledger as ledger, constraint_pairs as pairs
from .c_cube import publish
from .decide import assess, prediction, summarize
from .split import FOLDS, PRIVATE, PUBLIC


def select(data, deployment):
    eligible = [k for k in c.CANDIDATES if c.gate(data["summary"], k)["pass_fit"]]
    if not eligible:
        raise ValueError("No candidate may advance")
    return min(eligible, key=lambda k: (-data["summary"][k]["auroc"],
                                       deployment["arms"][k]["max_deployment_bytes"],
                                       deployment["arms"][k]["mean_cpu_p95_ms"]))


def winner():
    data = c.published()
    if ledger.build() != (PUBLIC / "constraint_lineage.csv").read_text(encoding="utf-8"):
        raise ValueError("Public ledger does not reproduce")
    return select(data, ledger._read("deploy_constraint"))


def _changed(before, after):
    """Keep affected (fit position, output) pairs in ignored storage only."""
    y, fold = c.observe.index()
    changes = {}
    for i in FOLDS:
        a, b = ((prediction(name, i)[1] > .5) != y[fold == i] for name in (before, after))
        for key, mask in (("fixed", a & ~b), ("introduced", ~a & b)):
            r, col = np.nonzero(mask)
            changes[f"{key}_{i}"] = np.column_stack((np.flatnonzero(fold == i)[r], col))
    c.observe.save(PRIVATE / "constraint_prune_changes.npz", **changes)
    return {key: sum(len(changes[f"{key}_{i}"]) for i in FOLDS) for key in ("fixed", "introduced")}


def score(full):
    small = full + "pruned"
    data = assess(("T", small, small + "_joint"))
    history = c.published()["folds"]
    if json.loads(json.dumps(data["folds"].pop("T"))) != history["T"]:
        raise ValueError("Baseline no longer reproduces during pruning")
    del data["summary"]["T"]
    data["winner"] = full
    data["threshold_changes"] = _changed(full, small)
    publish("grouped_constraint_pruned", data)
    folds = {**history, **data["folds"]}
    changes = pairs.compare_pruned(full, small, folds)
    for k, field in (("fixed", "wins"), ("introduced", "losses")):
        count = sum(row[field] for row in changes["class_decisions"][small][full].values())
        if count != data["threshold_changes"][k]:
            raise ValueError("Private and public change counts differ")
    publish("constraint_pruned_pairs", changes)
    print(small, data["summary"][small]["auroc"], data["threshold_changes"])


def _records(full):
    data = ledger._read("grouped_constraint_pruned")
    rows = data["folds"]
    small = full + "pruned"
    if data["winner"] != full or set(rows) != {small, small + "_joint"}:
        raise ValueError("Pruning must follow the selected full arm")
    c.repolarization._check_predictions(rows, tuple(rows))
    if {k: summarize(rr) for k, rr in rows.items()} != data["summary"]:
        raise ValueError("Deletion scores changed")
    return rows


def validated_winner():
    """The full fit and limited dev runners must both verify qualification and pruning."""
    full = winner()
    rows = _records(full)
    replay = ledger._read("constraint_pruned_replay")
    deployment = ledger._read("deploy_constraint_pruned")
    ledger._deployment(deployment, replay, rows, names=tuple(rows), phase="constraint_pruned")
    direct = pairs.compare_pruned(full, full + "pruned", {**c.published()["folds"], **rows})
    if direct != ledger._read("constraint_pruned_pairs"):
        raise ValueError("Pruning audit changed")
    return full


def run(stage):
    full = winner()
    small = full + "pruned"
    with threadpool_limits({"fit": 4, "replay": 3}.get(stage, 1)):
        if stage == "fit":
            c.fit((small,), prune=True)
        elif stage == "score":
            score(full)
        elif stage == "replay":
            publish("constraint_pruned_replay", c.replay(_records(full), c.audited_inputs(True)))
        elif stage == "deploy":
            _records(full)
            publish("deploy_constraint_pruned", c.deployment((small,), prune=True))
        elif stage == "verify":
            print("Validated winner and deletion:", validated_winner(), small)
        else:
            raise ValueError("Unknown stage")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score", "replay", "deploy", "verify"))
    run(parser.parse_args().stage)
