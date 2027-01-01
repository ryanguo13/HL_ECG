"""Build the eight I rows from public fit aggregates only."""

import csv
from io import StringIO
from math import isfinite

from .decide import average, summarize, trigger
from .order_ledger import GRID, _digest
from .repolarization import CONTROLS, OUTPUTS, _check_rows, contrasts, gate
from .repolarization_pairs import MODELS, _summary
from .split import FOLDS, PUBLIC
from .trajectory_ledger import _counts, _read

GROUPS = ("MI_only", "STTC_MI")
PAIRED = ("fixed_vs_hloop", "introduced_vs_hloop", "retained_hloop", "retained_hloop_fraction",
          "repaired_hloop_new", "repaired_hloop_new_fraction", "wins_vs_hloop", "losses_vs_hloop")


def _scores(data):
    folds, old = data["folds"], _read("grouped_trajectory")["folds"]
    _check_rows(folds, {k: old[k] for k in ("T", "C", "C_joint", "G", "Hloop", "Hloop_joint")})
    if sum(r["n"] for r in folds["T"]) != 17072:
        raise ValueError("Incomplete fit support")
    for name in OUTPUTS:
        primary = name.removesuffix("_joint")
        for i, row, t in zip(FOLDS, folds[name], folds["T"], strict=True):
            auc = row["inner_macro_auroc"]
            grid = [(v, p) for v, p in zip(auc, GRID, strict=True) if name == primary or p[1] == 1]
            if (row["fold"] != i or row["n"] != t["n"] or row["grid"] != GRID
                    or not all(_digest(row[k + "_sha256"]) for k in ("scores", "probabilities"))
                    or auc != folds[primary][i]["inner_macro_auroc"] or not all(0 <= v <= 1 for v in auc)
                    or row["chosen"] != max(grid)[1]):
                raise ValueError("Invalid fold, digest or inner selection")
            classes = list(row["classes"].values())
            if (any(row["macro"][k] != average(classes, k) for k in ("auroc", "auprc", "delta_auroc"))
                    or row["decisions"] != {k: sum(a[k] for a in classes) for k in t["decisions"]}):
                raise ValueError("Invalid macro or decision totals")
            for section, keys in (("classes", t["classes"]), ("groups", GROUPS)):
                for k in keys:
                    a, b = row[section][k], t[section][k]
                    if (any(a[f] != b[f] for f in ("positive", "negative", "pairs")) or a["pairs"] <= 0
                            or a["rate"] != a["loss"] / a["pairs"] or a["auroc"] != 1 - a["rate"]
                            or a["delta_auroc"] != a["auroc"] - b["auroc"]
                            or a["loss"] != b["loss"] - a["fixed"] + a["introduced"]
                            or a["fp"] + a["fn"] != b["fp"] + b["fn"] - a["wins"] + a["losses"]):
                        raise ValueError("Inconsistent ranking or decisions for " + k)
    summary = {k: summarize(rows) for k, rows in folds.items()}
    if (data["summary"] != summary or data["decisions"] != {k: gate(summary, k) for k in CONTROLS}
            or data["residual_folds"] != {k: trigger(folds["T"], k) for k in ("C", "D")}
            or data["contrasts"] != {k + s: contrasts(summary, k, s) for k in CONTROLS for s in ("", "_joint")}):
        raise ValueError("Inconsistent summary, gate or contrasts")
    return summary


def _pairs(report, folds):
    if report["models"] != list(MODELS) or set(report["groups"]) != set(GROUPS):
        raise ValueError("Invalid paired models or groups")
    for group, section in report["groups"].items():
        rows = section["folds"]
        # Recreate fractions from half-loss counts and pool within-fold counts only.
        if _summary([_counts(r) for r in rows]) != section:
            raise ValueError("Inconsistent pair totals or fractions")
        for i, row in zip(FOLDS, rows, strict=True):
            h = row["arms"]["Hloop"]
            for name in MODELS:
                a, b = row["arms"][name], folds[name][i]["groups"][group]
                if (any(row[k] != b[k] for k in ("positive", "negative", "pairs"))
                        or any(a[k] != b[k] for k in ("loss", "fp", "fn"))
                        or (a["fixed_vs_t"], a["introduced_vs_t"]) != (b["fixed"], b["introduced"])
                        or a["retained_hloop"] > min(a["fixed_vs_t"], h["fixed_vs_t"])
                        or a["repaired_hloop_new"] > min(a["fixed_vs_hloop"], h["introduced_vs_t"])):
                    raise ValueError("Inconsistent pair evidence for " + group)


def _deployment(deploy, replay, folds):
    errors, arms = replay["max_abs_error"], deploy["arms"]
    if (replay["arms"] != 8 or replay["outer_heads"] != 40 or replay["held_out_records"] != 17072
            or not replay["prediction_hashes_match"] or not replay["selection_and_calibration_match"]
            or set(errors) != {"mean", "scores", "probability", "ridge", "pair"}
            or any(not 0 <= v <= (1e-7 if k in ("ridge", "pair") else 2e-10) for k, v in errors.items())):
        raise ValueError("Invalid replay")
    if (deploy["phase"] != "repolarization" or deploy["split"] != "fit" or deploy["cpu_threads"] != 1
            or deploy["rows_per_fold"] != 32 or not deploy["reverse_order_bitwise_equal"]
            or deploy["threshold_placeholders"] != [.5] * 5 or set(arms) != set(OUTPUTS)):
        raise ValueError("Incomplete I deployment")
    for name, arm in arms.items():
        primary, rows = name.removesuffix("_joint"), arm["folds"]
        if (not _digest(arm["inference_sha256"]) or arm["inference_sha256"] != arms[primary]["inference_sha256"]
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
    data, pairs, deploy = (_read(k) for k in ("grouped_repolarization", "repolarization_pairs",
                                             "deploy_repolarization"))
    summary = _scores(data)
    _pairs(pairs, data["folds"])
    _deployment(deploy, _read("repolarization_replay"), data["folds"])
    rows = []
    for name in OUTPUTS:
        joint = name.endswith("_joint")
        ref = "Hloop_joint" if joint else "Hloop"
        s, h, stats = summary[name], summary[ref], deploy["arms"][name]
        role = "equal_penalty" if joint else "candidate" if name in CONTROLS else "control"
        row = dict(phase="repolarization", arm=name, role=role, hloop_reference=ref,
                   fit_group_macro_auroc=f"{s['auroc']:.10f}", delta_vs_T=f"{s['delta']:+.10f}",
                   delta_vs_Hloop=f"{s['auroc'] - h['auroc']:+.10f}", folds_up=s["positive_folds"],
                   fit_group_macro_auprc=f"{s['auprc']:.10f}")
        for cls in ("MI", "STTC"):
            key, delta = cls.lower(), s["by_class"][cls]
            row[key + "_auroc"] = f"{average(data['folds'][name], 'classes', cls, 'auroc'):.10f}"
            row[key + "_delta_vs_T"] = f"{delta:+.10f}"
            row[key + "_delta_vs_Hloop"] = f"{delta - h['by_class'][cls]:+.10f}"
        for group in GROUPS:
            prefix, target = group.lower() + "_", s["groups"][group]
            row[prefix + "rate"] = f"{target['rate']:.10f}"
            for label, base in (("T", summary["T"]), ("Hloop", h)):
                row[prefix + "delta_vs_" + label] = f"{target['rate'] - base['groups'][group]['rate']:+.10f}"
            row[prefix + "fixed_vs_T"], row[prefix + "introduced_vs_T"] = target["fixed"], target["introduced"]
            # Only the main arms have direct Hloop pair intersections.
            a = {} if joint else pairs["groups"][group]["total"]["arms"][name]
            row.update({prefix + k.replace("hloop", "Hloop"): a.get(k) for k in PAIRED})
        row.update({k: s["decisions"][k] for k in ("fp", "fn", "wins", "losses", "both_wrong")})
        row.update(max_bytes=stats["max_deployment_bytes"], mean_fold_cpu_p95_ms=f"{stats['mean_cpu_p95_ms']:.6f}",
                   gate=("advance" if data["decisions"][name]["pass_fit"] else "stop") if name in CONTROLS else "")
        rows.append(row)
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


if __name__ == "__main__":
    text = build()
    path = PUBLIC / "repolarization_lineage.csv"
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise ValueError("Published repolarization ledger differs")
    if not path.exists():
        path.write_text(text, encoding="utf-8", newline="\n")
    print(text, end="")
