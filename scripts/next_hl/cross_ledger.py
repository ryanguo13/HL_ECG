"""Verify and reproduce the public, grouped-fit AC ledger without private data."""

from collections import Counter
import csv
from hashlib import sha256
from io import StringIO

import numpy as np

from harness.evaluate_policy import _npy
from . import cross_design as design
from .constraint_ledger import _deployment, _read
from .decide import trigger
from .cross import CONTROLS, NAMES, ONLY_CONTROLS, REFS, _check, gate
from .cross_cases import CLASSES, HYP_NEG, MODELS, OTHER_REST, check_public
from .morphology_ledger import _matched, _render
from .observe import PARTS
from .spatial_ledger import DECISIONS, _pairs, _scores
from .split import FOLDS, PUBLIC

REPORTS = ("grouped_cross", "cross_pairs", "cross_cases", "deploy_cross", "cross_replay")
PRUNED = ("ACdiag", "ACcross", "ACoff")
WIDTHS = dict(AC=960, ACshift=960, ACabs=960, ACrms=960, ACraw=960, ACdiag=384, ACcross=576, ACoff=0)


def _partitions(replay, folds):
    from .cross_fit import SAME
    rows = replay["partitions"]
    if replay["training_partitions_checked"] != 15 or [tuple(r["held"]) for r in rows] != list(PARTS):
        raise ValueError("Incomplete AC partition set")
    for row in rows:
        if (row["train"] != sum(r["n"] for r in folds["T"] if r["fold"] not in row["held"])
                or row["missing"] != 26):
            raise ValueError("Invalid AC training or missing support")
        errors = row["max_error"]
        if (set(errors) != {"ridge", "mean", "scores", "probability"} or set(row["controls"]) != set(SAME)
                or not all(0 <= e < (1e-7 if k == "ridge" else 2e-10)
                           for k, e in {**errors, **row["controls"]}.items())):
            raise ValueError("AC replay tolerance exceeded")
    for field, key in (("max_error", "max_abs_error"), ("controls", "all_grid_max_abs_error")):
        if replay[key] != {k: max(r[field][k] for r in rows) for k in rows[0][field]}:
            raise ValueError("Wrong maximum replay error")


def _sources(deploy):
    if (MODELS != REFS + NAMES or tuple(WIDTHS) != NAMES or tuple(design.NAMES) != NAMES
            or {k: design.width(k) for k in NAMES} != WIDTHS):
        raise ValueError("Changed AC arm order or number of columns")
    thresholds = len(_npy(np.full(5, .5, dtype="<f8")))
    for name in NAMES:
        arm, source = deploy["arms"][name], design.source(name)
        if (arm["inference_sha256"] != sha256(source).hexdigest()
                or any(r["inference_bytes"] != len(source) or r["thresholds_bytes"] != thresholds
                       or not 0 <= r["max_absolute_error"] < 2e-10 for r in arm["folds"])):
            raise ValueError("Changed AC inference source, size or probability")


def _projection(hist):
    """Joint T, K, P and off-arm counts. Both eleven-bit layouts end in the off arm."""
    counts = Counter()
    for bits, count in hist.items():
        counts[bits[:3] + bits[-1]] += count
    return counts


def _off(cases, old):
    if (old["models"][:3] != list(REFS) or old["models"][-1] != "ABoff"
            or cases["models"] != list(MODELS) or set(old["groups"]) != set(cases["groups"])):
        raise ValueError("Off-arm comparison slots changed")
    for key, panel in cases["groups"].items():
        previous = old["groups"][key]["patterns"]
        for now, then in zip(panel["patterns"], previous, strict=True):
            if (any(now[k] != then[k] for k in ("positive", "negative"))
                    or now["ties"][-1] != then["ties"][-1]
                    or any(_projection(now[k]) != _projection(then[k]) for k in ("rank2", "fn", "fp"))):
                raise ValueError("ACoff does not reproduce ABoff joint rankings or decisions")
    for now, then in zip(cases["tracked"]["patterns"], old["tracked"]["patterns"], strict=True):
        if any(_projection(now[k]) != _projection(then[k]) for k in ("new_fn", "recovered_fn")):
            raise ValueError("ACoff changed the historical J/K cohorts")


def _anchors(cases, pairs):
    """Cross-check K comparisons from an independent pair counter and historical off-arm masks."""
    groups = cases["groups"]
    for key, panel in pairs["groups"].items():
        for row, other in zip(panel["folds"], groups[key]["folds"], strict=True):
            for name in ("P", *NAMES):
                target = row["arms"][name]["vs"]["K"]
                actual = other["arms"][name]["vs"]["K"]
                # The independent pair ledger stores K's loss and its repairs
                # separately. Their difference is the shared half-tie mass.
                if "shared" not in target:
                    target = dict(target, shared=row["arms"]["K"]["loss"] - target["fixed"])
                if any(target[k] != v for k, v in actual.items()):
                    raise ValueError("Different K comparison in AC joint masks")
    # Matching each arm's FN and FP totals does not identify the same-record errors.
    for name in ("P", *NAMES):
        for cls in CLASSES:
            actual = groups[cls]["total"]["arms"][name]["vs"]["K"]
            if pairs["class_decisions"][name]["K"][cls] != {k: actual[k] for k in DECISIONS}:
                raise ValueError("Different K class decisions in AC joint masks")
    _off(cases, _read("direction_cases"))


def verify(data, pairs, cases, deploy, replay):
    _check(data)
    folds = data["folds"]
    prior = _read("grouped_direction")["folds"]
    summary = _scores(data, names=NAMES, references={k: prior[k] for k in REFS})
    _matched(data["matched_grid"], folds, names=("P", *NAMES))
    _pairs(pairs, folds, names=("P", *NAMES))
    check_public(cases, folds)
    _anchors(cases, pairs)
    if (data["residual_folds"] != {k: trigger(folds["T"], k) for k in ("C", "D")}
            or data["decisions"] != {"AC": gate(data, cases)}):
        raise ValueError("AC decision drift")
    _partitions(replay, folds)
    _deployment(deploy, replay, folds, names=NAMES, phase="cross", distinct_sources=True)
    _sources(deploy)
    return summary


def build():
    reports = list(map(_read, REPORTS))
    data, pairs, cases, deploy, _ = reports
    summary = verify(*reports)
    table = _render(data, pairs, deploy, summary, names=NAMES, phase="cross",
                    candidate="AC", pruned=PRUNED)
    rows = list(csv.DictReader(StringIO(table)))
    for row in rows:
        name = row["arm"]
        row["cross_columns"] = WIDTHS[name]
        row["total_columns"] = 3350 + WIDTHS[name]
        row["mechanism_control"] = name in CONTROLS
        row["mi_only_control"] = name in ONLY_CONTROLS
        row["delta_vs_P"] = f"{summary[name]['auroc'] - summary['P']['auroc']:+.10f}"
        row["folds_up_vs_P"] = sum(a["macro"]["auroc"] > b["macro"]["auroc"] for a, b in
                                   zip(data["folds"][name], data["folds"]["P"], strict=True))
        row["matched_10_10_mi_auroc"] = f"{data['matched_grid']['mean'][name]['MI']:.10f}"
        for k in ("MI_norm", HYP_NEG, OTHER_REST):
            rate = cases["groups"][k]["mean_rate"][name]
            row[k + "_rate"] = "" if rate is None else f"{rate:.10f}"
        vs = cases["groups"]["MI"]["total"]["arms"][name]["vs"]
        for base in ("P", "AC"):
            for field in ("fixed", "introduced"):
                row[f"mi_{field}_vs_{base}"] = vs[base][field] if base in vs else ""
        row["mi_retained_AC_over_P"] = vs["AC"]["retained_over_P"] if "AC" in vs else ""
        tracked = cases["tracked"]["total"]
        row["hyp_recovered_JK_new_fn"] = tracked["new_fn"][name]["tp"]
        row["hyp_relapsed_JK_recovered_fn"] = tracked["recovered_fn"][name]["fn"]
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


if __name__ == "__main__":
    path = PUBLIC / "cross_lineage.csv"
    text = build()
    if path.exists() and path.read_bytes() != text.encode("utf-8"):
        raise ValueError("Published AC ledger differs")
    if not path.exists():
        path.write_text(text, encoding="utf-8", newline="\n")
    print("Verified grouped-fit AC ledger")
