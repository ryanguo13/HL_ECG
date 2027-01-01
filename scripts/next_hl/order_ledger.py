"""Reconcile the public G evidence and emit the six new fit-only ledger rows."""

import csv
from io import StringIO
import json
from math import isclose, isfinite
import re

import numpy as np

from .decide import summarize, trigger
from .order import contrast, gate
from .split import FOLDS, PUBLIC

ARMS = ("G", "Gshift", "Gcount")
OUTPUTS = ARMS + tuple(k + "_joint" for k in ARMS)
BASELINES = ("T", "C", "C_joint")
GRID = [[lam, mult] for lam in (1, 10, 100) for mult in (1, 10)]


def _read(name):
    return json.loads((PUBLIC / (name + ".json")).read_bytes())


def _digest(value):
    return re.fullmatch("[0-9a-f]{64}", value) is not None


def _scores(data):
    old, split = _read("grouped_second"), _read("split")
    folds = data["folds"]
    if (set(folds) != set(BASELINES + OUTPUTS) or split["n"] != 17072
            or sum(r["n"] for r in split["folds"]) != split["n"]
            or any(folds[k] != old["folds"][k] for k in BASELINES)):
        raise ValueError("Incomplete G evaluation or changed T/C references")
    for name in OUTPUTS:
        primary = name.removesuffix("_joint")
        for i, row, part in zip(FOLDS, folds[name], split["folds"], strict=True):
            if (row["fold"] != i or part["outer"] != i or row["n"] != part["n"]
                    or not all(_digest(row[k + "_sha256"]) for k in ("scores", "probabilities"))):
                raise ValueError("Invalid outer fold or prediction digest")
            auc = row["inner_macro_auroc"]
            candidates = [(v, params) for v, params in zip(auc, GRID, strict=True)
                          if name == primary or params[1] == 1]
            if (row["grid"] != GRID or auc != folds[primary][i]["inner_macro_auroc"]
                    or not all(0 <= v <= 1 for v in auc) or row["chosen"] != max(candidates)[1]):
                raise ValueError("Invalid inner selection")
            classes = row["classes"]
            for k, n in zip(split["classes"], part["positives"], strict=True):
                a = classes[k]
                if (a["positive"] != n or a["negative"] != part["n"] - n
                        or a["pairs"] != a["positive"] * a["negative"]
                        or a["auroc"] != 1 - a["loss"] / a["pairs"]):
                    raise ValueError("Invalid class support or ranking")
            base = folds["T"][i]
            for metric in ("auroc", "auprc"):
                for k, a in classes.items():
                    ref = base["classes"][k][metric]
                    if a["base_" + metric] != ref or a["delta_" + metric] != a[metric] - ref:
                        raise ValueError("Invalid fold contrast")
                # The published macro delta is the mean of within-class differences.
                for field in (metric, "base_" + metric, "delta_" + metric):
                    if row["macro"][field] != np.mean([a[field] for a in classes.values()]):
                        raise ValueError("Invalid macro score")
            if row["decisions"] != {k: sum(a[k] for a in classes.values()) for k in row["decisions"]}:
                raise ValueError("Inconsistent threshold decisions")
    summary = {name: summarize(rows) for name, rows in folds.items()}
    if (data["summary"] != summary
            or data["residual_folds"] != {k: trigger(folds["T"], k) for k in ("C", "D")}
            or data["contrasts"] != {"selected": contrast(summary), "joint": contrast(summary, "_joint")}
            or data["decisions"] != {"G": gate(summary)}):
        raise ValueError("Published summary, contrasts or gate changed")
    return summary


def _pairs(pairs, folds):
    original = _read("balanced_neighbors")["groups"]["MI_only"]["folds"]
    if pairs["group"] != "MI_only" or pairs["shared_fn_models"] != list("TABCDE"):
        raise ValueError("Changed group or shared-miss models")
    for design, suffix in (("primary", ""), ("joint", "_joint")):
        section = pairs[design]
        models = ["T"] + [k + suffix for k in ("C", *ARMS)]
        rows, total = section["folds"], section["total"]
        if section["models"] != models or total["shared_fn"] != 523:
            raise ValueError("Wrong pair references or missed set")
        for i, row, prior in zip(FOLDS, rows, original, strict=True):
            target = folds["T"][i]["groups"]["MI_only"]
            if (prior["fold"] != i or row["outer"] != i or row["shared_fn"] != prior["events"]
                    or any(row[k] != target[k] for k in ("positive", "negative", "pairs"))):
                raise ValueError("Inconsistent MI pair support")
            c = folds[models[1]][i]["groups"]["MI_only"]
            for name in models:
                a, b = row["arms"][name], folds[name][i]["groups"]["MI_only"]
                if (any(a[k] != b[k] for k in ("loss", "fp", "fn"))
                        or b["pairs"] != row["pairs"] or b["rate"] != a["loss"] / row["pairs"]
                        or (a["fixed_vs_t"], a["introduced_vs_t"]) != (b["fixed"], b["introduced"])
                        or a["loss"] != target["loss"] - b["fixed"] + b["introduced"]
                        or a["loss"] != c["loss"] - a["fixed_vs_c"] + a["introduced_vs_c"]
                        or a["fp"] + a["fn"] != c["fp"] + c["fn"] - a["wins_vs_c"] + a["losses_vs_c"]
                        or not 0 <= a["recovered_shared_fn"] <= row["shared_fn"]
                        or name in ("T", "C") and a["recovered_shared_fn"]):
                    raise ValueError("MI pair or decision mismatch for " + name)
        for row in (*rows, total):
            if set(row["arms"]) != set(models):
                raise ValueError("Missing paired arm")
            fixed = row["arms"][models[1]]["fixed_vs_t"]
            for a in row["arms"].values():
                if (not 0 <= a["retained_c"] <= min(fixed, a["fixed_vs_t"])
                        or a["retained_c_fraction"] != (a["retained_c"] / fixed if fixed else None)):
                    raise ValueError("Inconsistent retention")
            overlap = row["g_vs_shift"]
            for kind in ("fixed", "introduced"):
                both = overlap["both_" + kind]
                for key, name in zip(("g", "shift"), models[2:4]):
                    only = overlap[key + "_only_" + kind]
                    if min(both, only) < 0 or both + only != row["arms"][name][kind + "_vs_c"]:
                        raise ValueError("Inconsistent G versus shift overlap")
        for field in ("positive", "negative", "pairs", "shared_fn"):
            if total[field] != sum(r[field] for r in rows):
                raise ValueError("Pair support total mismatch")
        for path in [("g_vs_shift",)] + [("arms", k) for k in models]:
            values = [r[path[0]] if len(path) == 1 else r["arms"][path[1]] for r in (*rows, total)]
            for field, value in values[-1].items():
                if field != "retained_c_fraction" and value != sum(a[field] for a in values[:-1]):
                    raise ValueError("Pair total mismatch")


def _deployment(deploy, replay, folds):
    errors = replay["max_abs_error"]
    if (replay["arms"] != 6 or replay["outer_heads"] != 30 or replay["held_out_records"] != 17072
            or not replay["prediction_hashes_match"] or not replay["selection_and_calibration_match"]
            or set(errors) != {"mean", "scores", "probability", "ridge", "pair"}
            or any(not 0 <= v <= (1e-7 if k in ("ridge", "pair") else 2e-10) for k, v in errors.items())):
        raise ValueError("Incomplete G replay")
    arms = deploy["arms"]
    if (deploy["phase"] != "order" or deploy["split"] != "fit" or deploy["cpu_threads"] != 1
            or deploy["rows_per_fold"] != 32 or not deploy["reverse_order_bitwise_equal"]
            or deploy["threshold_placeholders"] != [.5] * 5 or set(arms) != set(OUTPUTS)):
        raise ValueError("Incomplete deployment audit")
    for name, arm in arms.items():
        primary = name.removesuffix("_joint")
        rows = arm["folds"]
        if (not _digest(arm["inference_sha256"]) or arm["inference_sha256"] != arms[primary]["inference_sha256"]
                or arm["max_deployment_bytes"] != max(r["deployment_bytes"] for r in rows)
                or arm["max_absolute_error"] != max(r["max_absolute_error"] for r in rows)
                or not isclose(arm["mean_cpu_p95_ms"], sum(r["cpu_p95_ms"] for r in rows) / 5,
                               rel_tol=1e-14)):
            raise ValueError("Deployment summary mismatch")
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
    data, pairs = _read("grouped_order"), _read("order_pairs")
    deploy = _read("deploy_order")
    summary = _scores(data)
    _pairs(pairs, data["folds"])
    _deployment(deploy, _read("order_replay"), data["folds"])
    buf = StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["phase", "arm", "role", "c_reference", "fit_group_macro_auroc", "delta_vs_T",
                     "delta_vs_C", "folds_up", "fit_group_macro_auprc", "mi_auroc", "mi_delta_vs_T",
                     "mi_delta_vs_C", "mi_only_rate", "mi_only_fixed_vs_T", "mi_only_introduced_vs_T",
                     "mi_only_fixed_vs_C", "mi_only_introduced_vs_C", "mi_only_retained_C_fraction",
                     "mi_only_wins_vs_C", "mi_only_losses_vs_C", "mi_only_recovered_shared_fn",
                     "fp", "fn", "wins", "losses", "both_wrong", "max_bytes", "mean_fold_cpu_p95_ms", "gate"])
    for name in OUTPUTS:
        joint = name.endswith("_joint")
        ref = "C_joint" if joint else "C"
        role = "equal_penalty" if joint else "candidate" if name == "G" else "control"
        s, c = summary[name], summary[ref]
        a = pairs["joint" if joint else "primary"]["total"]["arms"][name]
        stats, d = deploy["arms"][name], s["decisions"]
        mi = sum(r["classes"]["MI"]["auroc"] for r in data["folds"][name]) / len(FOLDS)
        decision = ("advance" if data["decisions"]["G"]["pass_fit"] else "stop") if name == "G" else ""
        writer.writerow(["order", name, role, ref, f"{s['auroc']:.10f}", f"{s['delta']:+.10f}",
                         f"{s['auroc'] - c['auroc']:+.10f}", s["positive_folds"], f"{s['auprc']:.10f}",
                         f"{mi:.10f}", f"{s['by_class']['MI']:+.10f}",
                         f"{s['by_class']['MI'] - c['by_class']['MI']:+.10f}",
                         f"{s['groups']['MI_only']['rate']:.10f}", a["fixed_vs_t"], a["introduced_vs_t"],
                         a["fixed_vs_c"], a["introduced_vs_c"], f"{a['retained_c_fraction']:.10f}",
                         a["wins_vs_c"], a["losses_vs_c"], a["recovered_shared_fn"],
                         d["fp"], d["fn"], d["wins"], d["losses"], d["both_wrong"],
                         stats["max_deployment_bytes"], f"{stats['mean_cpu_p95_ms']:.6f}", decision])
    return buf.getvalue()


if __name__ == "__main__":
    text = build()
    path = PUBLIC / "order_lineage.csv"
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise ValueError("Published order ledger differs")
    if not path.exists():
        path.write_text(text, encoding="utf-8", newline="\n")
    print(text)
