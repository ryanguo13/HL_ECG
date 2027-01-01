"""Predeclared fit-only comparisons. No access to dev or external predictions."""

from hashlib import sha256
import json

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from harness.metrics import SUPERCLASS_NAMES as CLASSES
from .metrics import compare
from .nested import FIRST, OOF, SECOND, index, options
from .split import FOLDS, PUBLIC

PRIMARY = {"A": "HYP_CD", "B": "STTC_MI", "C": "MI_only", "D": "CD_other",
           "E": "HYP_other"}
GROUPS = {"C": ("MI_only", "MI"), "D": ("CD_other", "CD")}


def trigger(rows, name):
    group, cls = GROUPS[name]
    return [i for i, row in enumerate(rows)
            if min(row["groups"][group]["positive"], row["groups"][group]["negative"]) >= 30
            and row["groups"][group]["rate"] > row["classes"][cls]["rate"]]


def average(rows, *path):
    def get(row):
        for key in path:
            row = row[key]
        return row
    a = [get(r) for r in rows]
    return None if None in a else float(np.mean(a))


def summarize(rows):
    groups = {}
    for g in rows[0]["groups"]:
        groups[g] = {key: average(rows, "groups", g, key) for key in ("rate", "delta_rate")}
        groups[g].update({key: sum(r["groups"][g][key] for r in rows)
                          for key in ("fixed", "introduced", "shared", "fp", "fn")})
    return {
        "auroc": average(rows, "macro", "auroc"),
        "auprc": average(rows, "macro", "auprc"),
        "delta": average(rows, "macro", "delta_auroc"),
        "positive_folds": sum(r["macro"]["delta_auroc"] > 0 for r in rows),
        "by_class": {c: average(rows, "classes", c, "delta_auroc") for c in CLASSES},
        "groups": groups,
        "decisions": {key: sum(r["decisions"][key] for r in rows) for key in rows[0]["decisions"]},
        "fn_sttc": sum(r["classes"]["STTC"]["fn"] for r in rows),
    }


def decide(name, summary):
    result = summary[name]
    ref = summary["T"]
    checks = {"macro": result["delta"] >= .001, "folds": result["positive_folds"] >= 4,
              "class_floor": min(result["by_class"].values()) >= -.002}

    def improves(group, other="T"):
        a = result["groups"][group]["rate"]
        b = summary[other]["groups"][group]["rate"]
        return a is not None and b is not None and a < b

    if name == "E":
        def both(k):
            rows = [summary[k]["groups"][g]["rate"] for g in ("HYP_other", "STTC_MI")]
            return None if None in rows else sum(rows) / 2
        checks["group_vs_T_and_F"] = (all(both(k) is not None for k in ("E", "T", "F"))
                                      and both("E") < min(both("T"), both("F")))
        checks["macro_vs_F"] = result["auroc"] > summary["F"]["auroc"]
    else:
        checks["target"] = improves(PRIMARY[name])
    if name == "A":
        checks.update(no_STTC=improves("HYP_no_STTC"), vs_template=improves("HYP_CD", "A0"))
    if name == "B":
        recovered = ref["fn_sttc"] - result["fn_sttc"]
        cost = result["groups"]["STTC_no_MI"]["fp"] - ref["groups"]["STTC_no_MI"]["fp"]
        checks.update(vs_marginal=improves("STTC_MI", "B0"),
                      fp_tradeoff=recovered <= 0 or cost < recovered)
    if name in GROUPS:
        checks["class_gain"] = result["by_class"][GROUPS[name][1]] > 0
    return dict(checks=checks, pass_fit=all(checks.values()))


def prediction(name, i):
    with np.load(OOF / name / f"{i}.npz", allow_pickle=False) as data:
        a, p = data["scores"], data["prob"]
        grid = options(name.removesuffix("_joint"))
        j = int(data["best"])
        choice = dict(grid=grid, inner_macro_auroc=data["inner_auc"].tolist(), chosen=grid[j],
                      scores_sha256=sha256(a.astype("<f8").tobytes()).hexdigest(),
                      probabilities_sha256=sha256(p.astype("<f8").tobytes()).hexdigest())
        return a, p, choice


def assess(names):
    y, fold = index()
    per = {k: [] for k in names}
    for i in FOLDS:
        yv = y[fold == i]
        base = prediction("T", i)
        for name in names:
            s, p, choice = prediction(name, i)
            row = compare(yv, base[0], base[1], s, p)
            # Independently recompute to catch direction, tie and class order mistakes.
            np.testing.assert_allclose([row["macro"]["auroc"], row["macro"]["auprc"]],
                                       [roc_auc_score(yv, s), average_precision_score(yv, s)],
                                       rtol=0, atol=1e-12)
            per[name].append(dict(fold=i, **choice, **row))
    summary = {k: summarize(rows) for k, rows in per.items()}
    gates = {k: decide(k, summary) for k in PRIMARY if k in names}
    residuals = {k: trigger(per["T"], k) for k in GROUPS}
    return dict(summary=summary, decisions=gates, residual_folds=residuals, folds=per)


def candidates(phase):
    keys = FIRST
    if phase == "second":
        first = json.loads((PUBLIC / "grouped_first.json").read_bytes())
        keys = ("T",) + tuple(k for g, names in SECOND.items() if len(first["residual_folds"][g]) >= 4
                              for k in names)
    return keys + tuple(k + "_joint" for k in keys if k[0] in "ABCD")


def record(phase):
    result = assess(candidates(phase))
    path = PUBLIC / f"grouped_{phase}.json"
    data = json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != data:
        raise ValueError("Aggregate differs from recorded validation")
    if not path.exists():
        path.write_text(data, encoding="utf-8")
    for name, s in result["summary"].items():
        print(f"{name:10} {s['auroc']:.8f}  {s['delta']:+.8f}  {s['positive_folds']}/5")
    print(result["decisions"])
    print(result["residual_folds"])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["first", "second"])
    record(parser.parse_args().phase)
