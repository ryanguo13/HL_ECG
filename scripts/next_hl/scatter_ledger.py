"""Check and render the AK grouped-fit release using only public evidence."""

import csv
from hashlib import sha256
from io import StringIO

import numpy as np

from harness.evaluate_policy import _npy
from . import scatter_cases as cases
from .scatter import CONTROLS, NAMES, STTC_CONTROLS, REFS, _check, gate
from .constraint_ledger import _deployment, _read
from .decide import trigger
from .morphology_ledger import _matched, _render
from .observe import PARTS
from .orientation_ledger import _projection
from .spatial_ledger import DECISIONS, _pairs, _scores
from .split import PUBLIC

REPORTS = ("grouped_scatter", "scatter_pairs", "scatter_cases",
           "deploy_scatter", "scatter_replay", "scatter_verify")
CONTROL_ERRORS = ("off_AC", "same_AG", "unchanged_outputs", "duplicate_scores", "duplicate_penalty")
PRUNED = ("AKq", "AKr", "AKoff")
WIDTHS = dict(AK=336, AKshift=336, AKdiag=336, AKsame=336, AKq=192, AKr=144, AKoff=0)


def _partitions(replay, folds):
    rows = replay["partitions"]
    if replay["training_partitions_checked"] != 15 or [tuple(r["held"]) for r in rows] != list(PARTS):
        raise ValueError("Incomplete AK training partitions")
    if len({row["missing_i"] for row in rows}) != 1 or not 0 <= rows[0]["missing_i"] <= 17072:
        raise ValueError("Inconsistent I fallback support")
    for row in rows:
        if (row["train"] != sum(r["n"] for r in folds["T"] if r["fold"] not in row["held"])
                or row["missing"] != 26 or set(row["controls"]) != set(CONTROL_ERRORS)
                or set(row["max_error"]) != {"ridge", "mean", "scores", "probability"}):
            raise ValueError("Invalid AK training support or controls")
        for key, err in {**row["controls"], **row["max_error"]}.items():
            if not 0 <= err < (1e-7 if key == "ridge" else 2e-10):
                raise ValueError("AK replay tolerance exceeded")
    for field, key in (("max_error", "max_abs_error"), ("controls", "all_grid_max_abs_error")):
        if replay[key] != {k: max(r[field][k] for r in rows) for k in rows[0][field]}:
            raise ValueError("Wrong maximum AK replay error")


def _sources(deploy):
    from . import scatter_design as design, scatter_verify
    if (tuple(WIDTHS) != NAMES or tuple(design.NAMES) != NAMES or scatter_verify.WIDTHS != WIDTHS
            or {k: design.width(k) for k in NAMES} != WIDTHS):
        raise ValueError("Changed AK widths or order")
    thresholds = len(_npy(np.full(5, .5, dtype="<f8")))
    for name in NAMES:
        arm, source = deploy["arms"][name], design.source(name)
        if (arm["inference_sha256"] != sha256(source).hexdigest()
                or any(r["inference_bytes"] != len(source) or r["thresholds_bytes"] != thresholds
                       or not 0 <= r["max_absolute_error"] < 2e-10 for r in arm["folds"])):
            raise ValueError("Changed AK inference source, size or probability")


def _anchors(joint, pairs):
    old = _read("cross_cases")
    transfer = _read("transfer_cases")
    names = joint["models"]
    slots = [names.index(k) for k in REFS]
    prev = [old["models"].index(k) for k in REFS]
    same = [*slots, names.index("AKsame")]
    prior = [transfer["models"].index(k) for k in (*REFS, "AG")]
    i, j = names.index("AC"), names.index("AKoff")
    for g, panel in joint["groups"].items():
        for a, b, c in zip(panel["patterns"], old["groups"][g]["patterns"],
                           transfer["groups"][g]["patterns"], strict=True):
            for field in ("rank2", "fn", "fp"):
                if (any(bits[i] != bits[j] for bits, n in a[field].items() if n)
                        or _projection(a[field], slots) != _projection(b[field], prev)):
                    raise ValueError("AKoff or published reference outcomes changed")
                if _projection(a[field], same) != _projection(c[field], prior):
                    raise ValueError("AKsame differs from AG on the same pairs or decisions")
    for a, c in zip(joint["tracked"]["patterns"], transfer["tracked"]["patterns"], strict=True):
        if (set(a) != set(c) or any(_projection(a[k], same) != _projection(c[k], prior) for k in c)):
            raise ValueError("AKsame differs from AG on historical J/K cohorts")
    for g, group in pairs["groups"].items():
        for row, other in zip(group["folds"], joint["groups"][g]["folds"], strict=True):
            for name in ("P", "AC", *NAMES):
                target = row["arms"][name]["vs"]["K"]
                actual = other["arms"][name]["vs"]["K"]
                shared = row["arms"]["K"]["loss"] - target["fixed"]
                if any({**target, "shared": shared}[k] != v for k, v in actual.items()):
                    raise ValueError("Different K pair counts")
    for name in ("P", "AC", *NAMES):
        for cls in cases.CLASSES:
            actual = joint["groups"][cls]["total"]["arms"][name]["vs"]["K"]
            if pairs["class_decisions"][name]["K"][cls] != {k: actual[k] for k in DECISIONS}:
                raise ValueError("Different K decisions")


def _same_pairs(joint, group, name):
    """Compare any arm with AKsame on the two published half-loss layers."""
    first, second = (joint["models"].index(k) for k in ("AKsame", name))
    sums = [0, 0]
    for row in joint["groups"][group]["patterns"]:
        for bits, count in row["rank2"].items():
            if bits[first] != bits[second]:
                sums[int(bits[second])] += count
    return tuple(x/2 for x in sums)


def verify(data, pairs, joint, deploy, replay, verification):
    from . import scatter_verify

    _check(data)
    folds = data["folds"]
    old = _read("grouped_cross")["folds"]
    summary = _scores(data, names=NAMES, references={k: old[k] for k in REFS})
    _matched(data["matched_grid"], folds, names=("P", "AC", *NAMES))
    _pairs(pairs, folds, names=("P", "AC", *NAMES))
    cases.check_public(joint, folds)
    _anchors(joint, pairs)
    ag = _read("grouped_transfer")["folds"]["AG"]
    for row, ref in zip(folds["AKsame"], ag, strict=True):
        if any(row[k] != ref[k] for k in ("chosen", "classes", "groups", "decisions")):
            raise ValueError("Same-phase results differ from AG")
    if (data["residual_folds"] != {k: trigger(folds["T"], k) for k in ("C", "D")}
            or data["decisions"] != {"AK": gate(data, joint)}):
        raise ValueError("AK decision drift")
    scatter_verify.check_public(verification)
    _partitions(replay, folds)
    for row in replay["partitions"]:
        if (row["missing_i"] != verification["summary"]["missing"]
                or row["missing"] != verification["summary"]["ac_missing"]):
            raise ValueError("Waveform and training fallback counts differ")
    _deployment(deploy, replay, folds, names=NAMES, phase="scatter", distinct_sources=True)
    _sources(deploy)
    return summary


def build():
    reports = list(map(_read, REPORTS))
    data, pairs, joint, deploy = reports[:4]
    summary = verify(*reports)
    table = _render(data, pairs, deploy, summary, names=NAMES, phase="scatter",
                    candidate="AK", pruned=PRUNED)
    rows = list(csv.DictReader(StringIO(table)))
    for row in rows:
        name = row["arm"]
        row["scatter_columns"] = WIDTHS[name]
        row["total_columns"] = 4310 + WIDTHS[name]
        row["mechanism_control"] = name in CONTROLS
        row["sttc_mi_control"] = name in STTC_CONTROLS
        for ref in ("P", "AC"):
            row["delta_vs_" + ref] = f"{summary[name]['auroc'] - summary[ref]['auroc']:+.10f}"
            row["folds_up_vs_" + ref] = sum(a["macro"]["auroc"] > b["macro"]["auroc"] for a, b in
                                            zip(data["folds"][name], data["folds"][ref], strict=True))
        grid = data["matched_grid"]["mean"][name]
        row["matched_10_10_sttc_hyp_auroc"] = f"{(grid['STTC']+grid['HYP'])/2:.10f}"
        for k in ("MI_norm", cases.HYP_NEG, cases.OTHER_REST):
            rate = joint["groups"][k]["mean_rate"][name]
            row[k + "_rate"] = "" if rate is None else f"{rate:.10f}"
        for group in ("STTC", "HYP", "STTC_MI", "HYP_no_STTC"):
            vs = joint["groups"][group]["total"]["arms"][name]["vs"]
            for base in ("P", "AC", "AK"):
                for field in ("fixed", "introduced"):
                    row[f"{group}_{field}_vs_{base}"] = vs[base][field] if base in vs else ""
            row[group + "_retained_AK_over_AC"] = vs["AK"]["retained_over_AC"] if "AK" in vs else ""
            for key, value in zip(("fixed", "introduced"), _same_pairs(joint, group, name), strict=True):
                row[f"{group}_{key}_vs_AKsame"] = value
        tracked = joint["tracked"]["total"]
        row["hyp_recovered_JK_new_fn"] = tracked["new_fn"][name]["tp"]
        row["hyp_relapsed_JK_recovered_fn"] = tracked["recovered_fn"][name]["fn"]
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


if __name__ == "__main__":
    path = PUBLIC / "scatter_lineage.csv"
    text = build().encode("utf-8")
    if path.exists() and path.read_bytes() != text:
        raise ValueError("Published AK ledger differs")
    if not path.exists():
        path.write_bytes(text)
    print("Verified grouped-fit AK ledger")
