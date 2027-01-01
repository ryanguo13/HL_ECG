"""Four attribution-only rows from the public, grouped fit ledgers for L."""

from copy import deepcopy
import csv
from io import StringIO

from harness.metrics import SUPERCLASS_NAMES as CLASSES
from .constraint_ledger import GRID, GROUPS, _counts, _deployment, _digest, _read
from .constraint_pairs import _summary
from .decide import average, summarize
from .split import FOLDS, PUBLIC

NAMES = ("Lwave", "Lprod", "Lboth", "Lfar")
REFS = ("T", "K")
TARGETS = ("MI_only", "STTC_MI")
DECISIONS = ("wins", "losses", "both_wrong")


def _scores(data, *, names=NAMES, references=None):
    folds = data["folds"]
    if references is None:
        old = _read("grouped_constraint")["folds"]
        references = {k: old[k] for k in REFS}
        references["Kpruned"] = _read("grouped_constraint_pruned")["folds"]["Kpruned"]
    if (set(folds) != {*references, *names}
            or any(folds[k] != v for k, v in references.items())
            or sum(r["n"] for r in folds["T"]) != 17072):
        raise ValueError("Changed references or arm set")
    for name in names:
        for i, r, base in zip(FOLDS, folds[name], folds["T"], strict=True):
            auc = r["inner_macro_auroc"]
            if (r["fold"] != i or r["n"] != base["n"] or r["grid"] != GRID
                    or not all(_digest(r[k + "_sha256"]) for k in ("scores", "probabilities"))
                    or not all(0 <= a <= 1 for a in auc) or len(auc) != len(GRID)
                    or r["chosen"] != max(zip(auc, GRID))[1]):
                raise ValueError("Invalid fold, selection or digest")
            classes = list(r["classes"].values())
            if (set(r["classes"]) != set(CLASSES) or set(r["groups"]) != set(base["groups"])
                    or any(r["macro"][key] != average(classes, key) for key in base["macro"])
                    or r["decisions"] != {k: sum(a[k] for a in classes) for k in base["decisions"]}):
                raise ValueError("Inconsistent macro scores or decisions")
            for section in ("classes", "groups"):
                for key, values in r[section].items():
                    _counts(values, base[section][key], key)
    summary = {k: summarize(rows) for k, rows in folds.items()}
    if data["summary"] != summary:
        raise ValueError("Grouped summary changed")
    return summary


def _decisions(d, old_errors, new_errors, same):
    if (any(type(d[k]) is not int or d[k] < 0 for k in DECISIONS)
            or d["both_wrong"] + d["wins"] != old_errors
            or d["both_wrong"] + d["losses"] != new_errors
            or (same and (d["wins"] or d["losses"]))):
        raise ValueError("Invalid paired threshold decisions")


def _pairs(pairs, folds, *, names=NAMES):
    models = REFS + names
    if (tuple(pairs["references"]) != REFS or tuple(pairs["models"]) != models
            or set(pairs["groups"]) != set(GROUPS)):
        raise ValueError("Changed pair models or groups")
    for key, group in pairs["groups"].items():
        rows = deepcopy(group["folds"])
        for i, row in zip(FOLDS, rows, strict=True):
            base = folds["T"][i]["groups"][key]
            if (row.pop("outer") != i or set(row["arms"]) != set(models)
                    or any(row[k] != base[k] for k in ("positive", "negative", "pairs"))):
                raise ValueError("Changed pair order or support")
            for name, arm in row["arms"].items():
                actual = folds[name][i]["groups"][key]
                if (set(arm["vs"]) != set(REFS) or any(arm[k] != actual[k] for k in ("loss", "fp", "fn"))
                        or any(arm["vs"]["T"][k] != actual[k] for k in ("fixed", "introduced", *DECISIONS))):
                    raise ValueError("Pair counts disagree with grouped fit")
                for ref, d in arm["vs"].items():
                    target = folds[ref][i]["groups"][key]
                    _decisions(d, target["fn"] + target["fp"], arm["fn"] + arm["fp"], name == ref)
                    fields = ("fixed", "introduced") + (("retained_over_T",) if ref == "K" else ())
                    if (any(not 0 <= d[k] <= row["pairs"] or d[k] % .5 for k in fields)
                            or d["fixed"] > target["loss"] or d["introduced"] > row["pairs"] - target["loss"]
                            or (name == ref and (d["fixed"] or d["introduced"]))):
                        raise ValueError("Invalid pair loss masses")
                    if ref == "K":
                        kept = d["retained_over_T"]
                        if (kept < target["fixed"] - d["introduced"] or kept < actual["fixed"] - d["fixed"]
                                or (name == "K" and kept != target["fixed"])):
                            raise ValueError("Inconsistent repair retention")
                        d.pop("retained_over_T_fraction")
                    # Rebuild all derived fields, fold means and pooled fractions from counts.
                    d.pop("kept_correct")
        if _summary(rows) != group:
            raise ValueError("Changed pair totals, rates or fractions")
    classes = pairs["class_decisions"]
    for name in models:
        for ref in REFS:
            for cls in CLASSES:
                d = classes[name][ref][cls]
                a, b = ([r["classes"][cls] for r in folds[k]] for k in (ref, name))
                _decisions(d, sum(r["fn"] + r["fp"] for r in a), sum(r["fn"] + r["fp"] for r in b),
                           name == ref)
                if ref == "T" and any(d[k] != sum(r[k] for r in b) for k in DECISIONS):
                    raise ValueError("Class decisions disagree with T")


def build():
    data, pairs = _read("grouped_spatial"), _read("spatial_pairs")
    deploy, replay = _read("deploy_spatial"), _read("spatial_replay")
    folds = data["folds"]
    summary = _scores(data)
    _pairs(pairs, folds)
    _deployment(deploy, replay, folds, names=NAMES, phase="spatial", distinct_sources=True)
    rows = []
    for name in NAMES:
        s, stats = summary[name], deploy["arms"][name]
        row = dict(phase="spatial", arm=name, role="attribution_only", gate="not_eligible",
                   fit_group_macro_auroc=f"{s['auroc']:.10f}", delta_vs_K=f"{s['auroc']-summary['K']['auroc']:+.10f}",
                   delta_vs_T=f"{s['delta']:+.10f}", delta_vs_Kpruned=f"{s['auroc']-summary['Kpruned']['auroc']:+.10f}",
                   folds_up_vs_T=s["positive_folds"], fit_group_macro_auprc=f"{s['auprc']:.10f}")
        row["folds_up_vs_K"] = sum(r["macro"]["auroc"] > k["macro"]["auroc"]
                                   for r, k in zip(folds[name], folds["K"], strict=True))
        row["lambda_multiplier_by_fold"] = "|".join(f"{a:g}x{b:g}" for a, b in (r["chosen"] for r in folds[name]))
        for cls in CLASSES:
            row[cls.lower() + "_auroc"] = f"{average(folds[name], 'classes', cls, 'auroc'):.10f}"
        for key in TARGETS:
            prefix, rate = key.lower() + "_", s["groups"][key]["rate"]
            row[prefix + "rate"] = f"{rate:.10f}"
            row[prefix + "delta_rate_vs_K"] = f"{rate-summary['K']['groups'][key]['rate']:+.10f}"
            d = pairs["groups"][key]["total"]["arms"][name]["vs"]["K"]
            for field in ("fixed", "introduced", *DECISIONS):
                row[prefix + field + "_vs_K"] = d[field]
            row[prefix + "retained_K_over_T"] = d["retained_over_T"]
            fraction = d["retained_over_T_fraction"]
            row[prefix + "retained_K_fraction"] = "" if fraction is None else f"{fraction:.10f}"
        for field in DECISIONS:
            row[field + "_vs_K"] = sum(pairs["class_decisions"][name]["K"][c][field] for c in CLASSES)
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
    path = PUBLIC / "spatial_lineage.csv"
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise ValueError("Published spatial ledger differs")
    if not path.exists():
        path.write_text(text, encoding="utf-8", newline="\n")
    print(text, end="")


if __name__ == "__main__":
    main()
