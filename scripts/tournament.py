"""Verify the four registered dev runs and produce row-level comparisons."""

from __future__ import annotations

import argparse
import csv
import json

from scripts.build_round import ROUND_ONE, ROUND_TWO
from scripts.compare_runs import write_pair
from scripts.family_summary import _counts, _load, _pairs
from scripts.record_run import ROOT, verify

ROUNDS = {1: ("F3", ROUND_ONE), 2: ("Y", ROUND_TWO)}


def auroc(report):
    return report["metrics"]["threshold_free"]["macro_auroc"]


def winner(reports):
    if len(reports) != 4:
        raise ValueError("Exactly four challengers are required")
    return min(reports, key=lambda n: (-auroc(reports[n]), reports[n]["deployment_bytes"], n))


def advance(parent, best, reports):
    slim = best + "_pruned"
    chosen = best
    if (auroc(reports[slim]) >= auroc(reports[best])
            and reports[slim]["deployment_bytes"] < reports[best]["deployment_bytes"]):
        chosen = slim
    return chosen if auroc(reports[chosen]) > auroc(reports[parent]) else parent


def checked_run(root, name):
    run = _load(root, name)
    cache = root / "results/cache"
    verified = verify(cache / name, cache / "sources" / name)
    # Latency is host-specific. All other registered values must replay exactly.
    for key in ("cpu_p95_ms",):
        verified[key] = run.report[key]
    if verified != run.report:
        raise ValueError(f"{name}: cached run differs from registration")
    return run


def ensure_pairs(root, runs):
    """Never replace a ledger. Reconstruct and compare all partitions on reruns."""
    pairs = _pairs(runs)
    arena = root / "arena"
    for (a, b), pair in pairs.items():
        path = arena / "comparisons" / f"{a}_to_{b}.json"
        if not path.exists():
            write_pair(arena, a, b, runs[a], runs[b])
        if json.loads(path.read_text(encoding="utf-8")) != pair:
            raise ValueError(f"Incorrect decision ledger {a} → {b}")
    return pairs


def adjudicate(number, *, pruned=False, root=ROOT):
    parent, branches = ROUNDS[number]
    with (root / "arena/lineage.csv").open(encoding="utf-8", newline="") as fp:
        history = {r["name"]: r for r in csv.DictReader(fp)}
    runs = {n: checked_run(root, n) for n in (parent, *branches)}
    best = winner({n: runs[n].report for n in branches})
    if pruned:
        slim = best + "_pruned"
        runs[slim] = checked_run(root, slim)
    for n, run in runs.items():
        if n != parent and history[n]["parent"] != (parent if n in branches else best):
            raise ValueError(f"{n}: wrong parent")
        if (run.report["weights_sha256"] != history[n]["weights_sha256"]
                or auroc(run.report) != float(history[n]["dev_auroc"])):
            raise ValueError(f"{n}: inconsistent lineage")
    pairs = ensure_pairs(root, runs)
    for n, run in runs.items():
        print(n, f'{auroc(run.report):.9f}', run.report["deployment_bytes"])
    print("winner", best)
    if pruned:
        print("advances", advance(parent, best, {n: r.report for n, r in runs.items()}))
    for (a, b), pair in pairs.items():
        print(a, b, *(_counts(pair[m]) for m in ("tuned", "fixed_05")))
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", type=int, choices=ROUNDS)
    parser.add_argument("--pruned", action="store_true")
    args = parser.parse_args()
    adjudicate(args.round, pruned=args.pruned)
