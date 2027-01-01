"""Reconcile the public J/K fit evidence and emit the 18 registered ledger rows."""

import csv
from io import StringIO
from math import isclose, isfinite

from harness.metrics import SUPERCLASS_NAMES
from .constraint import CANDIDATES, GROUPS, NAMES, OUTPUTS, REFS, gate
from .decide import average, summarize, trigger
from .order_ledger import GRID, _digest, _read
from .split import FOLDS, PUBLIC


def _counts(a, base, key):
    if (any(a[k] != base[k] for k in ("positive", "negative", "pairs"))
            or a["pairs"] <= 0 or a["pairs"] != a["positive"] * a["negative"]
            or a["rate"] != a["loss"] / a["pairs"] or a["auroc"] != 1 - a["rate"]
            or a["delta_rate"] != (a["loss"] - base["loss"]) / a["pairs"]
            or a["shared"] + a["fixed"] != base["loss"] or a["shared"] + a["introduced"] != a["loss"]
            or a["fp"] + a["fn"] != a["both_wrong"] + a["losses"]
            or base["fp"] + base["fn"] != a["both_wrong"] + a["wins"]):
        raise ValueError("Inconsistent ranking or decisions for " + key)
    for metric in ("auroc", "auprc"):
        if (not 0 <= a[metric] <= 1 or a["base_" + metric] != base[metric]
                or a["delta_" + metric] != a[metric] - base[metric]):
            raise ValueError("Invalid fold contrast for " + key)


def _matched(grid, folds):
    """The fixed (10,10) comparison has no calibration and no eligibility to advance."""
    if grid["grid"] != [10, 10] or any(set(grid[k]) != set(NAMES) for k in ("folds", "mean")):
        raise ValueError("Wrong matched grid or arms")
    for name, rows in grid["folds"].items():
        for i, r in zip(FOLDS, rows, strict=True):
            if (set(r) != {"macro", *SUPERCLASS_NAMES, *GROUPS} or not all(0 <= v <= 1 for v in r.values())
                    or not isclose(r["macro"], sum(r[c] for c in SUPERCLASS_NAMES) / 5, abs_tol=1e-14, rel_tol=0)):
                raise ValueError("Invalid matched grid scores")
            selected = folds[name][i]
            if selected["chosen"] == grid["grid"]:
                for section, keys, metric in (("classes", SUPERCLASS_NAMES, "auroc"), ("groups", GROUPS, "rate")):
                    if any(abs(selected[section][k][metric] - r[k]) > 1e-12 for k in keys):
                        raise ValueError("Matched grid differs from the selected cell")
        if grid["mean"][name] != {k: average(rows, k) for k in rows[0]}:
            raise ValueError("Wrong matched grid mean")


def _scores(data):
    folds = data["folds"]
    old = _read("grouped_repolarization")["folds"]
    if (set(folds) != set(REFS + OUTPUTS) or any(folds[k] != old[k] for k in REFS)
            or sum(r["n"] for r in folds["T"]) != 17072):
        raise ValueError("Incomplete evaluation or changed reference")
    for name in OUTPUTS:
        primary = name.removesuffix("_joint")
        for i, row, t in zip(FOLDS, folds[name], folds["T"], strict=True):
            auc = row["inner_macro_auroc"]
            eligible = [(v, p) for v, p in zip(auc, GRID, strict=True) if name == primary or p[1] == 1]
            if (row["fold"] != i or row["n"] != t["n"] or row["grid"] != GRID
                    or not all(_digest(row[k + "_sha256"]) for k in ("scores", "probabilities"))
                    or not all(0 <= v <= 1 for v in auc) or auc != folds[primary][i]["inner_macro_auroc"]
                    or row["chosen"] != max(eligible)[1]):
                raise ValueError("Invalid fold, digest or inner selection")
            if primary in ("Jnone", "Jall"):
                control = name.replace("Jnone", "Hloop").replace("Jall", "Irel")
                if any(row[k] != old[control][i][k] for k in ("chosen", "macro", "decisions")):
                    raise ValueError("Open or closed control no longer reproduces " + control)
            classes = list(row["classes"].values())
            if (set(row["classes"]) != set(SUPERCLASS_NAMES)
                    or any(row["macro"][k] != average(classes, k)
                           for k in ("auroc", "auprc", "delta_auroc", "delta_auprc"))
                    or row["decisions"] != {k: sum(a[k] for a in classes) for k in t["decisions"]}):
                raise ValueError("Invalid macro or decision totals")
            for section, keys in (("classes", SUPERCLASS_NAMES), ("groups", GROUPS)):
                for key in keys:
                    _counts(row[section][key], t[section][key], key)
    summary = {k: summarize(rows) for k, rows in folds.items()}
    if (data["summary"] != summary or data["decisions"] != {k: gate(summary, k) for k in CANDIDATES}
            or data["residual_folds"] != {k: trigger(folds["T"], k) for k in ("C", "D")}):
        raise ValueError("Changed summary or qualification gate")
    _matched(data["matched_grid"], folds)
    return summary


def _deployment(deploy, replay, folds, *, names=OUTPUTS, phase="constraint", distinct_sources=False):
    errors, arms = replay["max_abs_error"], deploy["arms"]
    if (replay["arms"] != len(names) or replay["outer_heads"] != len(names) * len(FOLDS)
            or replay["held_out_records"] != 17072 or not replay["prediction_hashes_match"]
            or not replay["selection_and_calibration_match"] or not replay["exact_zeros"]
            or set(errors) != {"mean", "scores", "probability", "ridge"}
            or any(not 0 <= v <= (1e-7 if k == "ridge" else 2e-10) for k, v in errors.items())):
        raise ValueError("Invalid constraint replay")
    if (deploy["phase"] != phase or deploy["split"] != "fit" or deploy["cpu_threads"] != 1
            or deploy["rows_per_fold"] != 32 or not deploy["reverse_order_bitwise_equal"]
            or deploy["threshold_placeholders"] != [.5] * 5 or set(arms) != set(names)
            or len({a["inference_sha256"] for a in arms.values()}) != (len(names) if distinct_sources else 1)):
        raise ValueError("Incomplete constraint deployment or different inference sources")
    for name, arm in arms.items():
        primary, rows = name.removesuffix("_joint"), arm["folds"]
        if (not _digest(arm["inference_sha256"])
                or arm["max_deployment_bytes"] != max(r["deployment_bytes"] for r in rows)
                or arm["max_absolute_error"] != max(r["max_absolute_error"] for r in rows)
                or arm["mean_cpu_p95_ms"] != average(rows, "cpu_p95_ms")):
            raise ValueError("Invalid deployment summary")
        for i, r in zip(FOLDS, rows, strict=True):
            sizes = [r[k + "_bytes"] for k in ("inference", "weights", "thresholds")]
            if (r["outer"] != i or r["n"] != 32 or not _digest(r["weights_sha256"]) or min(sizes) <= 0
                    or not sum(sizes) == r["deployment_bytes"] < 64 * 1024**2
                    or not 0 <= r["max_absolute_error"] <= 2e-10
                    or not isfinite(r["cpu_p95_ms"]) or r["cpu_p95_ms"] <= 0):
                raise ValueError("Invalid deployed fold")
            if r["reused_from"] is not None and (
                    name == primary or r["reused_from"] != primary or folds[name][i] != folds[primary][i]
                    or dict(r, reused_from=None) != arms[primary]["folds"][i]):
                raise ValueError("Invalid timing reuse")


def build():
    data, deploy = _read("grouped_constraint"), _read("deploy_constraint")
    summary = _scores(data)
    _deployment(deploy, _read("constraint_replay"), data["folds"])
    rows = []
    for name in OUTPUTS:
        s, stats = summary[name], deploy["arms"][name]
        role = "fixed_m1" if name.endswith("_joint") else "candidate" if name in CANDIDATES else "control"
        row = dict(phase="constraint", arm=name, role=role, fit_group_macro_auroc=f"{s['auroc']:.10f}",
                   delta_vs_T=f"{s['delta']:+.10f}", delta_vs_Hloop=f"{s['auroc'] - summary['Hloop']['auroc']:+.10f}",
                   delta_vs_Irel=f"{s['auroc'] - summary['Irel']['auroc']:+.10f}", folds_up=s["positive_folds"],
                   fit_group_macro_auprc=f"{s['auprc']:.10f}")
        matched = data["matched_grid"]["mean"].get(name)
        row["matched_10_10_macro_auroc"] = f"{matched['macro']:.10f}" if matched else ""
        for cls in SUPERCLASS_NAMES:
            row[cls.lower() + "_auroc"] = f"{average(data['folds'][name], 'classes', cls, 'auroc'):.10f}"
            row[cls.lower() + "_delta_vs_T"] = f"{s['by_class'][cls]:+.10f}"
        for group in GROUPS:
            prefix, target = group.lower() + "_", s["groups"][group]
            row[prefix + "rate"] = f"{target['rate']:.10f}"
            row[prefix + "delta_vs_T"] = f"{target['delta_rate']:+.10f}"
            row[prefix + "fixed_vs_T"], row[prefix + "introduced_vs_T"] = target["fixed"], target["introduced"]
            row[prefix + "fp"], row[prefix + "fn"] = target["fp"], target["fn"]
        row.update({k: s["decisions"][k] for k in ("fp", "fn", "wins", "losses", "both_wrong")})
        row.update(max_bytes=stats["max_deployment_bytes"], mean_fold_cpu_p95_ms=f"{stats['mean_cpu_p95_ms']:.6f}",
                   gate=("advance" if data["decisions"][name]["pass_fit"] else "stop") if name in CANDIDATES else "")
        rows.append(row)
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


if __name__ == "__main__":
    text = build()
    path = PUBLIC / "constraint_lineage.csv"
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise ValueError("Published constraint ledger differs")
    if not path.exists():
        path.write_text(text, encoding="utf-8", newline="\n")
    print(text, end="")
