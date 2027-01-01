"""Reconcile the six M arms using public, grouped fit evidence only."""

import csv
from io import StringIO
from math import isclose

from .constraint_ledger import GROUPS, _deployment, _read
from .decide import average, trigger
from .morphology import NAMES, effects, gate
from .spatial_ledger import CLASSES, DECISIONS, REFS, _pairs, _scores
from .split import FOLDS, PUBLIC


def _matched(grid, folds, *, names=NAMES):
    expected = {"K", *names}
    if grid["grid"] != [10, 10] or any(set(grid[k]) != expected for k in ("folds", "mean")):
        raise ValueError("Wrong fixed grid or arms")
    for name, rows in grid["folds"].items():
        for i, row in zip(FOLDS, rows, strict=True):
            if (set(row) != {"macro", *CLASSES, *GROUPS} or not all(0 <= v <= 1 for v in row.values())
                    or not isclose(row["macro"], sum(row[k] for k in CLASSES) / len(CLASSES),
                                   rel_tol=0., abs_tol=1e-14)):
                raise ValueError("Invalid fixed grid scores")
            chosen = folds[name][i]
            if chosen["chosen"] == grid["grid"]:
                metrics = {k: chosen["classes"][k]["auroc"] for k in CLASSES}
                metrics.update({k: chosen["groups"][k]["rate"] for k in GROUPS})
                if any(abs(v - row[k]) > 1e-12 for k, v in metrics.items()):
                    raise ValueError("Fixed grid differs from selected scores")
        if grid["mean"][name] != {k: average(rows, k) for k in rows[0]}:
            raise ValueError("Invalid fixed grid mean")


def _verify(data, pairs, deploy, replay):
    old = _read("grouped_constraint")["folds"]
    folds = data["folds"]
    summary = _scores(data, names=NAMES, references={k: old[k] for k in REFS})
    _matched(data["matched_grid"], folds)
    if (data["residual_folds"] != {k: trigger(folds["T"], k) for k in ("C", "D")}
            or data["decisions"] != {"M": gate(data)} or data["effects"] != effects(data)):
        raise ValueError("Changed morphology gate, effects or residual groups")
    for a, b in zip(folds["Mopen"], folds["K"], strict=True):
        if any(a[k] != b[k] for k in ("chosen", "classes", "groups")):
            raise ValueError("Open morphology control differs from K")
    _pairs(pairs, folds, names=NAMES)
    _deployment(deploy, replay, folds, names=NAMES, phase="morphology")
    errors = replay["all_grid_max_abs_error"]
    if (replay["training_partitions_checked"] != 15 or replay["exact_HYP_constraints"] is not True
            or set(errors) != {"Mopen_vs_K", "non_HYP_vs_K", "expansion"}
            or not all(0 <= value < 2e-10 for value in errors.values())):
        raise ValueError("Invalid morphology all-grid replay")
    return summary


def _group(row, key, name, summary, pairs):
    group = summary[name]["groups"][key]
    base = summary["K"]["groups"][key]
    change = pairs["groups"][key]["total"]["arms"][name]["vs"]["K"]
    prefix = key.lower() + "_"
    row[prefix + "rate"] = f"{group['rate']:.10f}"
    row[prefix + "delta_rate_vs_K"] = f"{group['rate']-base['rate']:+.10f}"
    for field in ("fixed", "introduced", *DECISIONS):
        row[prefix + field + "_vs_K"] = change[field]
    # Lost repairs are a subset of new inversions against K. The denominator
    # counts K's actual repairs against T, not the net loss reduction.
    kept = change["retained_over_T"]
    row[prefix + "retained_K_over_T"] = kept
    row[prefix + "lost_K_over_T"] = base["fixed"] - kept
    fraction = change["retained_over_T_fraction"]
    row[prefix + "retained_K_fraction"] = "" if fraction is None else f"{fraction:.10f}"
    for field in ("fn", "fp"):
        row[prefix + field] = group[field]
        row[prefix + field + "_delta_vs_K"] = group[field] - base[field]


def build():
    data, pairs = _read("grouped_morphology"), _read("morphology_pairs")
    deploy, replay = _read("deploy_morphology"), _read("morphology_replay")
    summary = _verify(data, pairs, deploy, replay)
    return _render(data, pairs, deploy, summary, names=NAMES, phase="morphology",
                   candidate="M", pruned=("Mpruned",))


def _render(data, pairs, deploy, summary, *, names, phase, candidate, pruned):
    """Common grouped-fit CSV layout for HYP experiments against K."""
    folds, grid = data["folds"], data["matched_grid"]["mean"]
    rows = []
    for name in names:
        s, stats = summary[name], deploy["arms"][name]
        role = "candidate" if name == candidate else "pruned" if name in pruned else "control"
        status = "not_eligible"
        if name == candidate:
            status = "advance" if data["decisions"][candidate]["pass_fit"] else "stop"
        row = dict(phase=phase, arm=name, role=role, gate=status,
                   fit_group_macro_auroc=f"{s['auroc']:.10f}", delta_vs_K=f"{s['auroc']-summary['K']['auroc']:+.10f}",
                   delta_vs_T=f"{s['delta']:+.10f}", folds_up_vs_T=s["positive_folds"],
                   fit_group_macro_auprc=f"{s['auprc']:.10f}")
        row["folds_up_vs_K"] = sum(a["macro"]["auroc"] > b["macro"]["auroc"]
                                   for a, b in zip(folds[name], folds["K"], strict=True))
        row["lambda_multiplier_by_fold"] = "|".join(f"{a:g}x{b:g}" for a, b in (r["chosen"] for r in folds[name]))
        row["matched_10_10_macro_auroc"] = f"{grid[name]['macro']:.10f}"
        for key in ("macro", "HYP", "HYP_CD", "HYP_no_STTC"):
            suffix = "_delta_rate_vs_K" if key in GROUPS else "_delta_vs_K"
            row["matched_10_10_" + key.lower() + suffix] = f"{grid[name][key]-grid['K'][key]:+.10f}"
        for cls in CLASSES:
            auc = average(folds[name], "classes", cls, "auroc")
            row[cls.lower() + "_auroc"] = f"{auc:.10f}"
            row[cls.lower() + "_delta_vs_K"] = f"{auc-average(folds['K'], 'classes', cls, 'auroc'):+.10f}"
        for field in ("fn", "fp"):
            count, base = (sum(r["classes"]["HYP"][field] for r in folds[k]) for k in (name, "K"))
            row["hyp_" + field] = count
            row["hyp_" + field + "_delta_vs_K"] = count - base
        for key in GROUPS:
            _group(row, key, name, summary, pairs)
        target, base = (summary[k]["groups"]["HYP_no_STTC"] for k in (name, "K"))
        row["hyp_no_sttc_threshold_relief"] = (
            target["fn"] < base["fn"] and target["fn"] + target["fp"] <= base["fn"] + base["fp"])
        for field in DECISIONS:
            changes = pairs["class_decisions"][name]["K"]
            row["hyp_" + field + "_vs_K"] = changes["HYP"][field]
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
    path = PUBLIC / "morphology_lineage.csv"
    if path.exists() and path.read_bytes() != text.encode("utf-8"):
        raise ValueError("Published morphology ledger differs")
    if not path.exists():
        path.write_text(text, encoding="utf-8", newline="\n")
    print(text, end="")


if __name__ == "__main__":
    main()
