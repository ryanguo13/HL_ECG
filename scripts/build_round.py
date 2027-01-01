"""Build each registered tournament strategy into an exclusive local cache."""

from __future__ import annotations

import argparse
from importlib import import_module

from harness.audit_rules import audit_source
from scripts.build_candidate import ROOT

ROUND_ONE = ("W", "X", "Y", "Z")
BRANCHES = ROUND_ONE


def sources(branch, prune=False):
    if branch not in BRANCHES:
        raise ValueError("Unknown tournament branch")
    builder = import_module(f"policies.candidates.{branch}.builder")
    inference, training = builder.sources(prune=prune)
    audit_source(inference, "inference.py")
    audit_source(training, "training.py")
    return inference, training


def build(branch, prune=False, *, root=ROOT):
    inference, training = sources(branch, prune)
    name = branch + ("_pruned" if prune else "")
    dest = root / "results/cache/sources" / name
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "inference.py").write_bytes(inference)
    (dest / "training.py").write_bytes(training)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("branch", choices=BRANCHES)
    parser.add_argument("--prune", action="store_true")
    args = parser.parse_args()
    print(build(args.branch, args.prune))
