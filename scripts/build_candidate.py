"""Build a standalone two-file policy from the frozen seed and one feature block."""

from __future__ import annotations

import argparse
from pathlib import Path

from harness.audit_rules import audit_source

ROOT = Path(__file__).resolve().parents[1]
SWITCHES = {
    "F2": "INCLUDE_OUTLIER",
    "F3": "INCLUDE_REDUNDANT_VOLTAGES",
    "F4": "INCLUDE_SECOND_ORDER",
}
FAMILIES = ("F1", "F2", "F3", "F4", "F5")

_JOIN = """

FEATURE_NAMES += EXTRA_NAMES


def _kernel(x):
    base, checks = _seed_kernel(x)
    extra = np.stack([extra_features(row) for row in x])
    if extra.shape != (len(x), len(EXTRA_NAMES)) or not np.isfinite(extra).all():
        raise ValueError("Invalid feature block")
    return np.concatenate((base, extra), axis=1), checks
"""


def _once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected exactly one occurrence of {old!r}")
    return source.replace(old, new)


def sources(name: str, prune: bool = False, *, root=ROOT) -> tuple[bytes, bytes]:
    """Compose once, with every deployed line included in the audited source."""
    if name in ("F1", "F5"):
        if name == "F1":
            from policies.candidates.F1.builder import sources as assemble
        else:
            from policies.candidates.F5.builder import sources as assemble
        inference, training = assemble(prune=prune)
        audit_source(inference, "inference.py")
        audit_source(training, "training.py")
        return inference, training
    if name not in SWITCHES:
        raise ValueError(f"Unknown extension {name!r}")
    seed = root / "policies/seed_v0"
    directory = root / "policies/candidates" / name
    inference = (seed / "inference.py").read_text(encoding="utf-8")
    block = (directory / "extension.py").read_text(encoding="utf-8")
    if prune:
        block = _once(block, SWITCHES[name] + " = True", SWITCHES[name] + " = False")
    inference = _once(inference, "def _kernel(x):", "def _seed_kernel(x):")
    join = _JOIN
    if name == "F4":
        join = _once(join, "extra_features(row) for row in x",
                     'extra_features(row, weight=w) for row, w in zip(x, checks["weight"])')
    inference = inference.rstrip() + "\n\n\n" + block.rstrip() + join
    training = (seed / "training.py").read_bytes()
    audit_source(inference, "inference.py")
    audit_source(training, "training.py")
    return inference.encode("utf-8"), training


def build(name, prune=False, *, root=ROOT):
    inference, training = sources(name, prune, root=root)
    dest = root / "results/cache/sources" / (name + ("_pruned" if prune else ""))
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "inference.py").write_bytes(inference)
    (dest / "training.py").write_bytes(training)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=FAMILIES)
    parser.add_argument("--prune", action="store_true")
    args = parser.parse_args()
    print(build(args.family, args.prune))
