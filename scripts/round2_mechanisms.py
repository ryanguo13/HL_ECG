"""Resolve the prespecified F3/X/Y/R factorial cells and S's Z-only rescues."""

from __future__ import annotations

import json
import numpy as np

from harness.metrics import SUPERCLASS_NAMES
from scripts.record_run import ROOT
from scripts.tournament import checked_run, ensure_pairs


def retention(parent, a, b, joint):
    """All four arguments are same-shaped per-label correctness masks."""
    if any(x.dtype.kind != "b" or x.shape != parent.shape for x in (parent, a, b, joint)):
        raise ValueError("Boolean arrays of matching shape required")
    groups = {
        "only_a": ~parent & a & ~b,
        "only_b": ~parent & ~a & b,
        "both": ~parent & a & b,
        "neither": ~parent & ~a & ~b,
        "parent_correct": parent,
    }
    result = {}
    for name, mask in groups.items():
        total = int(mask.sum())
        correct = int((mask & joint).sum())
        result[name] = {"n": total, "joint_correct": correct, "joint_wrong": total - correct,
                        "correct_fraction": correct / total if total else None}
    return result


def analyze(root=ROOT):
    runs = {name: checked_run(root, name) for name in ("F3", "X", "Y", "R", "Z", "S")}
    if not all(np.array_equal(runs["Y"].y, r.y) for r in runs.values()):
        raise ValueError("Expected matching development labels")
    ensure_pairs(root, {n: runs[n] for n in ("F3", "X", "Y", "R")})
    result = {
        "dev_probability_sha256": {k: r.report["dev_probability_sha256"] for k, r in runs.items()},
        "split": "dev", "n": len(runs["Y"].y),
    }
    for mode in ("fixed_05", "tuned"):
        ok = {k: (r.p > (r.thresholds if mode == "tuned" else .5)) == r.y
              for k, r in runs.items()}
        cells = {}
        for name, a, joint in (("factorial", "X", "R"), ("probe", "Z", "S")):
            masks = [ok[k] for k in ("F3", a, "Y", joint)]
            cells[name] = {
                "parent": "F3", "a": a, "b": "Y", "joint": joint,
                "all": retention(*masks),
                "by_label": {label: retention(*(m[:, i] for m in masks))
                             for i, label in enumerate(SUPERCLASS_NAMES)},
            }
        result[mode] = cells
    return result


if __name__ == "__main__":
    report = analyze()
    dest = ROOT / "arena/round2/retention.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if dest.exists():
        if dest.read_text(encoding="utf-8") != data:
            raise ValueError("Existing analysis differs from the verified data")
    else:
        with dest.open("x", encoding="utf-8", newline="\n") as fp:
            fp.write(data)
    for mode in ("fixed_05", "tuned"):
        for name, row in report[mode].items():
            print(mode, name, {k: (v["joint_correct"], v["n"]) for k, v in row["all"].items()})
