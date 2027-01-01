"""Rebuild the O ledger using public aggregate fit evidence alone."""

import csv
from io import StringIO

from .coherence import REFS, CUTS, effects, gate
from .coherence_cases import check_public
from .coherence_design import NAMES, width
from .constraint_ledger import _deployment, _read
from .decide import average, trigger
from .morphology_ledger import _group, _matched
from .spatial_ledger import CLASSES, DECISIONS, GROUPS, _pairs, _scores
from .split import PUBLIC


def verify(data, pairs, cases, deploy, replay):
    old = _read("grouped_constraint")["folds"]
    folds = data["folds"]
    summary = _scores(data, names=NAMES, references={k: old[k] for k in REFS})
    _matched(data["matched_grid"], folds, names=NAMES)
    if (data["residual_folds"] != {k: trigger(folds["T"], k) for k in ("C", "D")}
            or data["decisions"] != {"O": gate(data)} or data["effects"] != effects(data)):
        raise ValueError("Changed coherence gate or comparisons")
    _pairs(pairs, folds, names=NAMES)
    check_public(cases, folds)
    if (any(a[k] != b[k] for a, b in zip(folds["Ozero"], folds["K"], strict=True)
            for k in ("chosen", "classes", "groups"))
            or data["matched_grid"]["folds"]["Ozero"] != data["matched_grid"]["folds"]["K"]
            or pairs["class_decisions"]["Ozero"] != pairs["class_decisions"]["K"]
            or any(row["arms"]["Ozero"] != row["arms"]["K"]
                   for group in pairs["groups"].values() for row in group["folds"])):
        raise ValueError("Ozero differs from K")
    _deployment(deploy, replay, folds, names=NAMES, phase="coherence", distinct_sources=True)
    errors = replay["all_grid_max_abs_error"]
    if (replay["training_partitions_checked"] != 15 or set(errors) != {"Ozero_vs_K"}
            or not 0 <= errors["Ozero_vs_K"] < 2e-10):
        raise ValueError("Invalid coherence all-grid replay")
    return summary


def build():
    data, pairs, cases, deploy, replay = map(_read, (
        "grouped_coherence", "coherence_pairs", "coherence_cases", "deploy_coherence", "coherence_replay"))
    summary = verify(data, pairs, cases, deploy, replay)
    folds, grid = data["folds"], data["matched_grid"]["mean"]
    rows = []
    for name in NAMES:
        s, stats = summary[name], deploy["arms"][name]
        role = "candidate" if name == "O" else "pruned" if name in CUTS else "control"
        status = "not_eligible"
        if name == "O":
            status = "advance" if data["decisions"]["O"]["pass_fit"] else "stop"
        row = dict(phase="coherence", arm=name, role=role, gate=status, new_columns=width(name),
                   fit_group_macro_auroc=f"{s['auroc']:.10f}", fit_group_macro_auprc=f"{s['auprc']:.10f}",
                   delta_vs_T=f"{s['delta']:+.10f}", folds_up_vs_T=s["positive_folds"],
                   delta_vs_K=f"{s['auroc']-summary['K']['auroc']:+.10f}")
        row["folds_up_vs_K"] = sum(a["macro"]["auroc"] > b["macro"]["auroc"]
                                   for a, b in zip(folds[name], folds["K"], strict=True))
        row["lambda_multiplier_by_fold"] = "|".join(f"{a:g}x{b:g}" for a, b in (r["chosen"] for r in folds[name]))
        for key in ("macro", "MI", "MI_only"):
            suffix = "_rate" if key in GROUPS else "_auroc"
            row["matched_10_10_" + key.lower() + suffix] = f"{grid[name][key]:.10f}"
        for cls in CLASSES:
            auc = average(folds[name], "classes", cls, "auroc")
            row[cls.lower() + "_auroc"] = f"{auc:.10f}"
            row[cls.lower() + "_delta_vs_K"] = f"{auc-average(folds['K'], 'classes', cls, 'auroc'):+.10f}"
        for key in GROUPS:
            _group(row, key, name, summary, pairs)
        for field in DECISIONS:
            changes = pairs["class_decisions"][name]["K"]
            row["mi_" + field + "_vs_K"] = changes["MI"][field]
            row[field + "_vs_K"] = sum(changes[c][field] for c in CLASSES)
            row[field + "_vs_T"] = s["decisions"][field]
        row.update(fp=s["decisions"]["fp"], fn=s["decisions"]["fn"], max_bytes=stats["max_deployment_bytes"],
                   mean_fold_cpu_p95_ms=f"{stats['mean_cpu_p95_ms']:.6f}")
        rows.append(row)
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def main():
    text = build()
    path = PUBLIC / "coherence_lineage.csv"
    if path.exists() and path.read_bytes() != text.encode("utf-8"):
        raise ValueError("Published coherence ledger differs")
    if not path.exists():
        path.write_text(text, encoding="utf-8", newline="\n")
    print("Checked seven fit-only arms and their paired controls")


if __name__ == "__main__":
    main()
