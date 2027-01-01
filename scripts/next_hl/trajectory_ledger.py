"""Reconcile public H fold, pair, replay and deployment evidence."""

import csv
from io import StringIO
import json
from math import isclose, isfinite

import numpy as np

from .decide import average, summarize, trigger
from .order_ledger import GRID, _digest
from .split import FOLDS, PUBLIC
from .trajectory import CONTROLS, OUTPUTS, contrasts, gate
from .trajectory_pairs import ARMS, MODELS, SHARED_FN_MODELS, _finish, _sum_counts


def _read(name):
    return json.loads((PUBLIC / (name + ".json")).read_bytes())


def _scores(data):
    folds = data["folds"]
    prior = _read("grouped_order")["folds"]
    refs = ("T", "C", "C_joint", "G")
    if (set(folds) != set(refs + OUTPUTS) or any(folds[k] != prior[k] for k in refs)
            or sum(r["n"] for r in folds["T"]) != 17072):
        raise ValueError("Incomplete H arms or changed references")
    for name in OUTPUTS:
        primary = name.removesuffix("_joint")
        for i, row, base in zip(FOLDS, folds[name], folds["T"], strict=True):
            if (row["fold"] != i or row["n"] != base["n"]
                    or not all(_digest(row[k + "_sha256"]) for k in ("scores", "probabilities"))):
                raise ValueError("Invalid outer fold or digest")
            auc = row["inner_macro_auroc"]
            options = [(v, p) for v, p in zip(auc, GRID, strict=True) if name == primary or p[1] == 1]
            if (row["grid"] != GRID or auc != folds[primary][i]["inner_macro_auroc"]
                    or not all(0 <= v <= 1 for v in auc) or row["chosen"] != max(options)[1]):
                raise ValueError("Invalid inner selection")
            classes = row["classes"]
            for kind, keys in (("classes", base["classes"]), ("groups", ("MI_only",))):
                for k in keys:
                    a, b = row[kind][k], base[kind][k]
                    if (any(a[f] != b[f] for f in ("positive", "negative", "pairs"))
                            or a["pairs"] <= 0 or a["rate"] != a["loss"] / a["pairs"]
                            or a["auroc"] != 1 - a["rate"] or a["shared"] + a["fixed"] != b["loss"]
                            or a["shared"] + a["introduced"] != a["loss"]
                            or a["fp"] + a["fn"] != a["both_wrong"] + a["losses"]
                            or b["fp"] + b["fn"] != a["both_wrong"] + a["wins"]):
                        raise ValueError("Invalid support, ranking or decisions for " + k)
                    for metric in ("auroc", "auprc"):
                        if a["base_" + metric] != b[metric] or a["delta_" + metric] != a[metric] - b[metric]:
                            raise ValueError("Invalid fold contrast")
            for metric in ("auroc", "auprc", "delta_auroc"):
                if row["macro"][metric] != np.mean([a[metric] for a in classes.values()]):
                    raise ValueError("Invalid macro score")
            if row["decisions"] != {k: sum(a[k] for a in classes.values()) for k in base["decisions"]}:
                raise ValueError("Invalid decision totals")
    summary = {k: summarize(rows) for k, rows in folds.items()}
    if (data["summary"] != summary or data["decisions"] != {k: gate(summary, k) for k in CONTROLS}
            or data["residual_folds"] != {k: trigger(folds["T"], k) for k in ("C", "D")}
            or data["contrasts"] != {k + s: contrasts(summary, k, s)
                                     for k in CONTROLS for s in ("", "_joint")}):
        raise ValueError("Summary, gate or contrasts differ")
    return summary


def _counts(row):
    """Only counts are additive. Recompute each fraction from its own denominator."""
    if isinstance(row, dict):
        return {k: _counts(v) for k, v in row.items() if k != "outer" and not k.endswith("_fraction")}
    if row < 0 or not float(2 * row).is_integer():
        raise ValueError("Invalid pair count")
    return row


def _pairs(pairs, folds):
    prior = _read("order_pairs")["primary"]["folds"]
    rows, total = pairs["folds"], pairs["total"]
    if (pairs["group"] != "MI_only" or pairs["models"] != list(MODELS)
            or pairs["shared_fn_models"] != list(SHARED_FN_MODELS) or total["shared_fn"] != 523):
        raise ValueError("Changed MI group or shared misses")
    rebuilt = [_counts(r) for r in rows]
    pooled = _sum_counts(rebuilt)
    for i, row, raw, old in zip(FOLDS, rows, rebuilt, prior, strict=True):
        if (any(row[k] != old[k] for k in ("outer", "positive", "negative", "pairs", "shared_fn"))
                or any(row["arms"][k][f] != v for k in ("T", "C", "G") for f, v in old["arms"][k].items())):
            raise ValueError("Changed MI pair references")
        for name in MODELS:
            a, target = row["arms"][name], folds[name][i]["groups"]["MI_only"]
            if (any(row[k] != target[k] for k in ("positive", "negative", "pairs"))
                    or any(a[k] != target[k] for k in ("loss", "fp", "fn"))
                    or (a["fixed_vs_t"], a["introduced_vs_t"]) != (target["fixed"], target["introduced"])
                    or a["recovered_shared_fn"] > row["shared_fn"]):
                raise ValueError("MI pair or threshold mismatch for " + name)
        cells = [row["positive_support"][k] for k in ("with_pair", "without_pair")]
        c, g = row["arms"]["C"], row["arms"]["G"]
        if (any(s["pairs"] != s["positive"] * row["negative"] for s in cells)
                or any(sum(s[k] for s in cells) != row[k] for k in ("positive", "pairs", "shared_cg"))
                or sum(s["c_loss"] for s in cells) != c["loss"] or sum(s["g_loss"] for s in cells) != g["loss"]
                or row["shared_cg"] != c["loss"] - g["fixed_vs_c"]):
            raise ValueError("Invalid positive support")
        for k in ARMS:
            a = row["arms"][k]
            if (a["retained_c"] > min(c["fixed_vs_t"], a["fixed_vs_t"])
                    or a["retained_g"] > min(g["fixed_vs_c"], a["fixed_vs_c"])
                    or any(s["arms"][k]["fixed_shared_cg"] > s["shared_cg"] for s in cells)
                    or any(sum(s["arms"][k][f] for s in cells) != a[f]
                           for f in ("loss", "fixed_vs_c", "introduced_vs_c", "fixed_shared_cg"))):
                raise ValueError("Invalid retention or stratified pair counts")
        raw["outer"] = i
        _finish(raw)
        if raw != row:
            raise ValueError("Invalid MI fold or retention fraction")
    _finish(pooled)
    if pooled != total:
        raise ValueError("MI pair totals differ")


def _deployment(deploy, replay, folds):
    errors, arms = replay["max_abs_error"], deploy["arms"]
    if (replay["arms"] != 8 or replay["outer_heads"] != 40 or replay["held_out_records"] != 17072
            or not replay["prediction_hashes_match"] or not replay["selection_and_calibration_match"]
            or set(errors) != {"mean", "scores", "probability", "ridge", "pair"}
            or any(not 0 <= v <= (1e-7 if k in ("ridge", "pair") else 2e-10) for k, v in errors.items())):
        raise ValueError("Incomplete H replay")
    if (deploy["phase"] != "trajectory" or deploy["split"] != "fit" or deploy["cpu_threads"] != 1
            or deploy["rows_per_fold"] != 32 or not deploy["reverse_order_bitwise_equal"]
            or deploy["threshold_placeholders"] != [.5] * 5 or set(arms) != set(OUTPUTS)):
        raise ValueError("Incomplete H deployment")
    for name, arm in arms.items():
        primary = name.removesuffix("_joint")
        rows = arm["folds"]
        if (not _digest(arm["inference_sha256"]) or arm["inference_sha256"] != arms[primary]["inference_sha256"]
                or arm["max_deployment_bytes"] != max(r["deployment_bytes"] for r in rows)
                or arm["max_absolute_error"] != max(r["max_absolute_error"] for r in rows)
                or not isclose(arm["mean_cpu_p95_ms"], average(rows, "cpu_p95_ms"), rel_tol=1e-14)):
            raise ValueError("Invalid deployment summary")
        for i, r in zip(FOLDS, rows, strict=True):
            sizes = [r[k + "_bytes"] for k in ("inference", "weights", "thresholds")]
            if (r["outer"] != i or r["n"] != 32 or not _digest(r["weights_sha256"])
                    or min(sizes) <= 0 or not sum(sizes) == r["deployment_bytes"] < 64 * 1024**2
                    or not 0 <= r["max_absolute_error"] <= 2e-10
                    or not isfinite(r["cpu_p95_ms"]) or r["cpu_p95_ms"] <= 0):
                raise ValueError("Invalid deployed fold")
            if r["reused_from"] is not None and (
                    name == primary or r["reused_from"] != primary or folds[name][i] != folds[primary][i]
                    or dict(r, reused_from=None) != arms[primary]["folds"][i]):
                raise ValueError("Invalid timing reuse")


def build():
    data, pairs, deploy = (_read(k) for k in ("grouped_trajectory", "trajectory_pairs", "deploy_trajectory"))
    summary = _scores(data)
    _pairs(pairs, data["folds"])
    _deployment(deploy, _read("trajectory_replay"), data["folds"])
    buf = StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["phase", "arm", "role", "c_reference", "fit_group_macro_auroc", "delta_vs_T",
                     "delta_vs_C", "delta_vs_G", "folds_up", "fit_group_macro_auprc", "mi_auroc",
                     "mi_delta_vs_T", "mi_delta_vs_C", "mi_delta_vs_G", "mi_only_rate",
                     "mi_only_delta_vs_T", "mi_only_delta_vs_C", "mi_only_delta_vs_G",
                     "mi_only_fixed_vs_T", "mi_only_introduced_vs_T", "mi_only_fixed_vs_C",
                     "mi_only_introduced_vs_C", "mi_only_fixed_vs_G", "mi_only_introduced_vs_G",
                     "mi_only_retained_C_fraction", "mi_only_retained_G_fraction",
                     "mi_only_wins_vs_C", "mi_only_losses_vs_C", "mi_only_recovered_shared_fn",
                     "fp", "fn", "wins", "losses", "both_wrong", "max_bytes", "mean_fold_cpu_p95_ms", "gate"])
    for name in OUTPUTS:
        joint = name.endswith("_joint")
        ref = "C_joint" if joint else "C"
        role = "equal_penalty" if joint else "candidate" if name in CONTROLS else "control"
        s, c, g = summary[name], summary[ref], summary["G"]
        target, d, stats = s["groups"]["MI_only"], s["decisions"], deploy["arms"][name]
        mi = average(data["folds"][name], "classes", "MI", "auroc")
        # Joint arms have T-relative counts, but no C/G pair intersections.
        a = {} if joint else pairs["total"]["arms"][name]
        decision = ""
        if name in CONTROLS:
            decision = "advance" if data["decisions"][name]["pass_fit"] else "stop"
        writer.writerow(["trajectory", name, role, ref, f"{s['auroc']:.10f}", f"{s['delta']:+.10f}",
                         *(f"{s['auroc'] - r['auroc']:+.10f}" for r in (c, g)), s["positive_folds"],
                         f"{s['auprc']:.10f}", f"{mi:.10f}", f"{s['by_class']['MI']:+.10f}",
                         *(f"{s['by_class']['MI'] - r['by_class']['MI']:+.10f}" for r in (c, g)),
                         f"{target['rate']:.10f}",
                         *(f"{target['rate'] - r['groups']['MI_only']['rate']:+.10f}" for r in (summary["T"], c, g)),
                         target["fixed"], target["introduced"],
                         *(a.get(k) for k in ("fixed_vs_c", "introduced_vs_c", "fixed_vs_g", "introduced_vs_g",
                                              "retained_c_fraction", "retained_g_fraction", "wins_vs_c",
                                              "losses_vs_c", "recovered_shared_fn")),
                         d["fp"], d["fn"], d["wins"], d["losses"], d["both_wrong"],
                         stats["max_deployment_bytes"], f"{stats['mean_cpu_p95_ms']:.6f}", decision])
    return buf.getvalue()


if __name__ == "__main__":
    text = build()
    path = PUBLIC / "trajectory_lineage.csv"
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise ValueError("Published trajectory ledger differs")
    if not path.exists():
        path.write_text(text, encoding="utf-8", newline="\n")
    print(text, end="")
