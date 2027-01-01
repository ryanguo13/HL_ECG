"""Reconcile the public fit, refit and Fold 9 summaries without loading any rows."""

import csv
from io import StringIO
from math import isclose, isfinite

from harness.metrics import SUPERCLASS_NAMES
from scripts.family_summary import DEV_N, DEV_SHA
from .constraint_ledger import _read, _scores, _deployment
from .constraint_prune import select
from .decide import summarize
from .split import PUBLIC

ARMS = ("K", "Kpruned")
PAIRS = (("K", "T"), ("Kpruned", "T"), ("Kpruned", "K"))


def changes(before, after, report):
    for rule, key in (("fixed_05", "at_0_5"), ("tuned", "at_val_tuned")):
        row = report[rule]
        for cls in SUPERCLASS_NAMES:
            a, b = before[key]["per_class"][cls], after[key]["per_class"][cls]
            d = row["per_class"][cls]
            if (a["support"] != b["support"] or a["fp"] + a["fn"] != d["wins"] + d["both_wrong"]
                    or b["fp"] + b["fn"] != d["losses"] + d["both_wrong"]
                    or d["added_false_positives"] + d["lost_positives"] != d["losses"]
                    or any(sum(t[k] for k in ("tp", "tn", "fp", "fn")) != DEV_N for t in (a, b))):
                raise ValueError("Invalid change counts for " + cls)
        if row["total"] != {k: sum(v[k] for v in row["per_class"].values()) for k in row["total"]}:
            raise ValueError("Invalid decision totals")


def verify_dev(dev, refit):
    registration = dev["registration"]
    if (dev["n"] != DEV_N or dev["split"] != "dev" or dev["official_fold"] != 9
            or not 0 < dev["patients"] <= DEV_N or dev["classes"] != list(SUPERCLASS_NAMES)
            or set(dev["models"]) != {"T", *ARMS} or registration["labels_sha256"] != DEV_SHA
            or set(registration["arms"]) != set(ARMS) or refit["winner"] != "K"
            or refit["split"] != "fit" or refit["n"] != 17072):
        raise ValueError("Development protocol changed")
    for name in ARMS:
        row = refit["arms"][name]
        best = max(range(len(refit["grid"])), key=lambda j: (row["grid_macro_auroc"][j], *refit["grid"][j]))
        if (any(registration["arms"][name][k] != row[k] for k in ("inference_sha256", "weights_sha256"))
                or row["best"] != best or row["chosen"] != refit["grid"][best]
                or not row["exact_zeros"] or not row["reverse_order_bitwise_equal"]
                or not 0 <= row["max_normal_error"] <= 1e-7
                or not 0 < row["deployment_bytes"] == sum(row[k + "_bytes"] for k in
                                                         ("inference", "weights", "thresholds")) < 64*1024**2):
            raise ValueError("Changed pre-dev artifact " + name)
    metrics = {k: r["metrics"] for k, r in dev["models"].items()}
    points = {}
    for name, values in metrics.items():
        free = values["threshold_free"]
        for metric in ("auroc", "auprc"):
            items = free["per_class_" + metric]
            if not isclose(sum(items[c] for c in SUPERCLASS_NAMES)/5, free["macro_" + metric],
                           rel_tol=0, abs_tol=1e-14):
                raise ValueError("Macro mismatch")
        points[name] = free["macro_auroc"]
    boot = dev["bootstrap"]
    if (boot["seed"], boot["draws"], boot["metric"]) != (2026, 1000, "macro_auroc"):
        raise ValueError("Incorrect resampling plan")
    for a, b in PAIRS:
        key = f"{a}_vs_{b}"
        changes(metrics[b], metrics[a], dev["comparisons"][key])
        for unit in ("record", "patient"):
            pair = boot[unit][key]
            if (pair["n_valid_pairs"] != 1000 or pair["delta"] != points[a] - points[b]
                    or pair["model_a_point"] != points[a] or pair["model_b_point"] != points[b]
                    or not -1 <= pair["ci95_low"] <= pair["ci95_high"] <= 1
                    or not isfinite(pair["boot_std_delta"])):
                raise ValueError("Invalid bootstrap comparison")
    strong = points["K"] >= .930 and boot["record"]["K_vs_T"]["ci95_low"] > 0
    if dev["strong_dev_evidence"] != strong:
        raise ValueError("Development gate changed")


def build():
    data, dep = _read("grouped_constraint"), _read("deploy_constraint")
    _scores(data)
    _deployment(dep, _read("constraint_replay"), data["folds"])
    prune = _read("grouped_constraint_pruned")
    if select(data, dep) != "K" or prune["winner"] != "K":
        raise ValueError("Wrong selected pair")
    _deployment(_read("deploy_constraint_pruned"), _read("constraint_pruned_replay"), prune["folds"],
                names=("Kpruned", "Kpruned_joint"), phase="constraint_pruned")
    dev, refit = _read("constraint_dev"), _read("constraint_refit")
    verify_dev(dev, refit)
    rows = []
    for name, source in zip(ARMS, (data, prune), strict=True):
        s = summarize(source["folds"][name])
        if s != source["summary"][name]:
            raise ValueError("Fit summary drift")
        model, full = dev["models"][name], refit["arms"][name]
        m = model["metrics"]
        free = m["threshold_free"]
        row = dict(name=name, parent="T" if name == "K" else "K", role="winner" if name == "K" else "deletion",
                   fit_group_macro_auroc=s["auroc"], dev_auroc=free["macro_auroc"], dev_auprc=free["macro_auprc"],
                   dev_f1_05=m["at_0_5"]["f1_macro"], dev_f1_tuned=m["at_val_tuned"]["f1_macro"])
        for unit in ("record", "patient"):
            pair = dev["bootstrap"][unit][name + "_vs_T"]
            for k in ("delta", "ci95_low", "ci95_high"):
                row[f"{unit}_{k}_vs_T"] = pair[k]
        row.update(deployment_bytes=full["deployment_bytes"], mean_batch_p95_ms=model["mean_batch_p95_ms"],
                   weights_sha256=full["weights_sha256"], strong_dev_evidence=dev["strong_dev_evidence"]
                   if name == "K" else "")
        rows.append(row)
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


if __name__ == "__main__":
    content = build()
    path = PUBLIC / "constraint_dev_lineage.csv"
    if path.exists() and path.read_text(encoding="utf-8") != content:
        raise ValueError("Dev ledger differs")
    if not path.exists():
        path.write_text(content, encoding="utf-8", newline="\n")
    print(content, end="")
