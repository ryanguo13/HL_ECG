"""Reconcile public N fit evidence and reproduce its six grouped ledger rows."""

from .constraint_ledger import _deployment, _read
from .decide import trigger
from .morphology_ledger import _matched, _render
from .spatial_ledger import REFS, _pairs, _scores
from .split import PUBLIC
from .voltage import effects, gate
from .voltage_design import NAMES


def _verify(data, pairs, deploy, replay):
    old = _read("grouped_constraint")["folds"]
    folds = data["folds"]
    summary = _scores(data, names=NAMES, references={k: old[k] for k in REFS})
    grid = data["matched_grid"]
    _matched(grid, folds, names=NAMES)
    if (data["residual_folds"] != {k: trigger(folds["T"], k) for k in ("C", "D")}
            or data["decisions"] != {"N": gate(data)} or data["effects"] != effects(data)):
        raise ValueError("Changed voltage gate, effects or residual groups")
    _pairs(pairs, folds, names=NAMES)
    # Equal aggregate losses alone do not ensure that the same records or
    # pairs were repaired. Check Nzero's direct paired evidence against K.
    if (any(a[k] != b[k] for a, b in zip(folds["Nzero"], folds["K"], strict=True)
            for k in ("chosen", "classes", "groups"))
            or grid["folds"]["Nzero"] != grid["folds"]["K"]
            or pairs["class_decisions"]["Nzero"] != pairs["class_decisions"]["K"]
            or any(row["arms"]["Nzero"] != row["arms"]["K"]
                   for group in pairs["groups"].values() for row in group["folds"])):
        raise ValueError("Nzero differs from K")
    _deployment(deploy, replay, folds, names=NAMES, phase="voltage", distinct_sources=True)
    errors = replay["all_grid_max_abs_error"]
    if (replay["training_partitions_checked"] != 15
            or set(errors) != {"Nzero_vs_K", "non_HYP_vs_K"}
            or not all(0 <= v < 2e-10 for v in errors.values())):
        raise ValueError("Invalid voltage all-grid replay")
    return summary


def build():
    data, pairs = _read("grouped_voltage"), _read("voltage_pairs")
    deploy, replay = _read("deploy_voltage"), _read("voltage_replay")
    summary = _verify(data, pairs, deploy, replay)
    return _render(data, pairs, deploy, summary, names=NAMES, phase="voltage",
                   candidate="N", pruned=("NS", "NC"))


def main():
    text = build()
    path = PUBLIC / "voltage_lineage.csv"
    if path.exists() and path.read_bytes() != text.encode("utf-8"):
        raise ValueError("Published voltage ledger differs")
    if not path.exists():
        path.write_text(text, encoding="utf-8", newline="\n")
    print(text, end="")


if __name__ == "__main__":
    main()
