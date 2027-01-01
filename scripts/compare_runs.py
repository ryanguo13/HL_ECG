"""Pair decisions by zero-based dev row. Do not include ECGs or source IDs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from harness.metrics import SUPERCLASS_NAMES
from scripts.record_run import ROOT, verify


def compare(y, base, challenger, base_thr, challenger_thr):
    """A win corrects a baseline error. A loss breaks a baseline success."""
    if y.ndim != 2 or y.shape[1] != 5 or y.shape != base.shape or y.shape != challenger.shape:
        raise ValueError("Expected three aligned five-column arrays")
    result = {}
    for label, before, after in (
        ("tuned", base_thr, challenger_thr), ("fixed_05", 0.5, 0.5)
    ):
        a, b = (base > before) == y, (challenger > after) == y
        rows = {}
        for i, name in enumerate(SUPERCLASS_NAMES):
            old, new = a[:, i], b[:, i]
            rows[name] = {
                "wins": np.flatnonzero(~old & new).tolist(),
                "losses": np.flatnonzero(old & ~new).tolist(),
                "both_wrong": np.flatnonzero(~old & ~new).tolist(),
                "both_correct_count": int((old & new).sum()),
            }
        result[label] = rows
    return result


def load_run(run, policy):
    report = verify(run, policy)
    with np.load(run / "dev.npz", allow_pickle=False) as data:
        return report, data["y"], data["p"], np.load(run / "thresholds.npy", allow_pickle=False)


def write_pair(arena, first, second, a, b):
    ra, ya, pa, ta = a
    rb, yb, pb, tb = b
    if not np.array_equal(ya, yb):
        raise ValueError("Unequal target arrays")
    result = compare(ya, pa, pb, ta, tb)
    result.update(baseline=first, challenger=second, n=len(ya),
                  baseline_sha256=ra["dev_probability_sha256"],
                  challenger_sha256=rb["dev_probability_sha256"])
    output = arena / "comparisons"
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{first}_to_{second}.json"
    with path.open("x", encoding="utf-8", newline="\n") as fp:
        fp.write(json.dumps(result, separators=(",", ":")) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("challenger", type=Path)
    args = parser.parse_args()
    a, b = args.baseline, args.challenger
    cache = ROOT / "results" / "cache"
    result = write_pair(ROOT / "arena", a.name, b.name,
                        load_run(cache / a.name, a), load_run(cache / b.name, b))
    for kind in ("tuned", "fixed_05"):
        print(kind, {k: [len(v["wins"]), len(v["losses"]), len(v["both_wrong"])]
                     for k, v in result[kind].items()})


if __name__ == "__main__":
    main()
