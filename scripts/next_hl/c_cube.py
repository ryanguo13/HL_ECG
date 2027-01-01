"""Prespecified C ablation. Reuse only the locked, fold-local observations."""

import json
import numpy as np
from threadpoolctl import threadpool_limits

from . import nested
from .blocks import load_blocks
from .decide import assess, decide
from .split import FOLDS, PUBLIC

SLICES = {"t": slice(1, 61), "p": slice(61, 77), "s": slice(77, 93)}
NEW = ("Ct", "Cp", "Cs", "Ctp", "Cts", "Cps")
CELLS = ("C0", *NEW, "C")


def split_c(full, control):
    if full.ndim != 2 or full.shape[1] != 93 or not np.array_equal(full[:, :1], control):
        raise ValueError("C0 is not the first C measurement")
    return {k: np.column_stack([control] + [full[:, SLICES[c]] for c in k[1:]]) for k in NEW}


def fit():
    nested.audit_heads()
    nested.verify_inputs()
    y, fold = nested.index()
    raw = load_blocks(["C"])
    blocks = split_c(raw["C"], raw["C0"])
    for held in nested.PARTS:
        nested.run_partition(held, y, fold, blocks, NEW)
    for name in NEW:
        for outer in FOLDS:
            for fixed in (False, True):
                nested.finalize(name, outer, fold, y, fixed)
    print("Completed six submodels and six uniform-penalty controls")


def locked_rows():
    source = json.loads((PUBLIC / "grouped_second.json").read_bytes())
    for name in ("T", "C", "C0", "C_joint", "C0_joint"):
        for i, row in enumerate(source["folds"][name]):
            from .decide import prediction
            saved = prediction(name, i)[2]
            stored = json.loads(json.dumps(saved))
            if any(row[key] != value for key, value in stored.items()):
                raise ValueError("Cached baseline changed")
    return source


def score():
    old = locked_rows()
    data = assess(NEW + tuple(name + "_joint" for name in NEW) + ("T",))
    if json.loads(json.dumps(data["folds"]["T"])) != old["folds"]["T"]:
        raise ValueError("T mismatch")
    data["decisions"] = {
        k: decide("C", {"T": data["summary"]["T"], "C": data["summary"][k]}) for k in NEW
    }
    for name, item in data["summary"].items():
        print(name, f"{item['delta']:+.8f}", item["positive_folds"], data["decisions"].get(name, {}).get("pass_fit"))
    publish("c_cube", data)


def publish(name, data):
    target = PUBLIC / f"{name}.json"
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
    if target.exists() and target.read_text(encoding="utf-8") != text:
        raise ValueError("Refusing to overwrite a different result")
    if not target.exists():
        target.write_text(text, encoding="utf-8", newline="\n")


def effects():
    from .c_effects import effect_tables
    from .c_pairs import analyze
    base = locked_rows()
    data = json.loads((PUBLIC / "c_cube.json").read_bytes())
    rows = base["folds"] | data["folds"]
    for suffix in ("", "_joint"):
        publish("c_effects" + suffix, effect_tables({k: rows[k + suffix] for k in CELLS}))
    publish("c_pairs", analyze())


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score", "effects"))
    stage = parser.parse_args().stage
    with threadpool_limits(4 if stage == "fit" else 1):
        {"fit": fit, "score": score, "effects": effects}[stage]()
