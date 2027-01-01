"""Build each registered tournament strategy into an exclusive local cache."""

from __future__ import annotations

import argparse
from importlib import import_module

from harness.audit_rules import audit_source
from scripts.block_control import training_source
from scripts.build_candidate import ROOT

ROUND_ONE = ("W", "X", "Y", "Z")
ROUND_TWO = ("R", "S", "T", "U")
BRANCHES = ROUND_ONE + ROUND_TWO


def sources(branch, prune=False, *, block=False):
    if branch not in BRANCHES:
        raise ValueError("Unknown tournament branch")
    if block and prune:
        raise ValueError("Block attribution is only defined for a complete branch")
    builder = import_module(f"policies.candidates.{branch}.builder")
    inference, training = builder.sources(prune=prune)
    if block:
        training = training_source(training, 583 if branch in ROUND_ONE else 1351)
    audit_source(inference, "inference.py")
    audit_source(training, "training.py")
    return inference, training


def build(branch, prune=False, *, block=False, root=ROOT):
    inference, training = sources(branch, prune, block=block)
    name = branch + ("_pruned" if prune else "_block" if block else "")
    dest = root / "results/cache/sources" / name
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "inference.py").write_bytes(inference)
    (dest / "training.py").write_bytes(training)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("branch", choices=BRANCHES)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--prune", action="store_true")
    variant.add_argument("--block", action="store_true")
    args = parser.parse_args()
    print(build(args.branch, args.prune, block=args.block))
