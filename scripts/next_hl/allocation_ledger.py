"""Reconcile AP's public grouped-fit evidence and write the seven registered rows."""

import csv
from hashlib import sha256
from io import StringIO
from math import isfinite

import numpy as np

from harness.evaluate_policy import _npy
from . import al_pairs, allocation_cases as cases, allocation_history, ao_pairs
from .allocation import CONTROLS, NAMES, REFS, STTC_CONTROLS, _check, gate
from .constraint_ledger import _deployment, _read
from .decide import trigger
from .morphology_ledger import _matched, _render
from .observe import PARTS
from .spatial_ledger import DECISIONS, _pairs, _scores
from .split import PUBLIC

REPORTS = ("grouped_allocation", "allocation_pairs", "allocation_cases", "deploy_allocation",
           "allocation_replay", "allocation_verify", "allocation_history")
CONTROL_ERRORS = ("off_AC", "base_AL", "unchanged_outputs", "duplicate_scores", "duplicate_penalty")
PRUNED = ("APbase", "APq", "APr", "APoff")
WIDTHS = dict(AP=672, APabs=672, APsort=672, APbase=336, APq=528, APr=480, APoff=0)
REFERENCES = {"P": "P", "AC": "AC", "AL": "APbase"}
PANELS = ("STTC", "HYP", "STTC_MI", "HYP_no_STTC")


def _partitions(replay, folds):
    rows = replay["partitions"]
    if replay["training_partitions_checked"] != 15 or [tuple(r["held"]) for r in rows] != list(PARTS):
        raise ValueError("Incomplete AP training partitions")
    if len({r["missing_i"] for r in rows}) != 1 or not 0 <= rows[0]["missing_i"] <= 17072:
        raise ValueError("Inconsistent I fallback support")
    for row in rows:
        if (row["train"] != sum(r["n"] for r in folds["T"] if r["fold"] not in row["held"])
                or row["missing"] != 26 or set(row["controls"]) != set(CONTROL_ERRORS)
                or set(row["max_error"]) != {"ridge", "mean", "scores", "probability"}):
            raise ValueError("Invalid AP training support or controls")
        for key, err in {**row["controls"], **row["max_error"]}.items():
            if not 0 <= err < (1e-7 if key == "ridge" else 2e-10):
                raise ValueError("AP replay tolerance exceeded")
    for field, key in (("max_error", "max_abs_error"), ("controls", "all_grid_max_abs_error")):
        if replay[key] != {k: max(r[field][k] for r in rows) for k in rows[0][field]}:
            raise ValueError("Wrong maximum AP replay error")


def _sources(deploy):
    from . import allocation_design as design

    if (tuple(WIDTHS) != NAMES or tuple(design.NAMES) != NAMES
            or tuple(design.CODES) != NAMES[:4] or {k: design.width(k) for k in NAMES} != WIDTHS):
        raise ValueError("Changed AP widths or order")
    thresholds = len(_npy(np.full(5, .5, dtype="<f8")))
    for name in NAMES:
        arm, source = deploy["arms"][name], design.source(name)
        if (arm["inference_sha256"] != sha256(source).hexdigest()
                or any(r["inference_bytes"] != len(source) or r["thresholds_bytes"] != thresholds
                       or not 0 <= r["max_absolute_error"] < 2e-10 for r in arm["folds"])):
            raise ValueError("Changed AP inference source, size or probability")


def _transitions(row):
    """Reconcile AC and AL deletion ledgers separately, using half-pair masses."""
    arms = row["arms"]
    for ref, field in (("AC", "off_to_ap"), ("APbase", "base_to_ap")):
        states = row[field]
        vs = arms["AP"]["vs"][ref]
        expected = {k: vs[k] for k in ("fixed", "introduced", "shared")}
        expected["kept_correct"] = row["pairs"] - sum(expected.values())
        for name in NAMES:
            kept = states["fixed"][name]["correct"]
            if name == "AP":
                retained = vs["fixed"]
            elif name == ref:
                retained = 0
            else:
                retained = arms[name]["vs"]["AP"]["retained_over_" + ref]
            if (any(sum(states[k][name].values()) != v for k, v in expected.items())
                    or sum(states[k][name]["wrong"] for k in expected) != arms[name]["loss"]
                    or kept != retained):
                raise ValueError("AP deletion outcomes disagree with the same pairs over " + ref)


def _anchors(joint, pairs):
    # cases.check_public already projects every rank and decision pattern onto
    # the original T/K/P/AC and AL ledgers, including the J/K cohorts.
    for panel in joint["groups"].values():
        for row in panel["folds"]:
            _transitions(row)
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


def _ao_support(history, report):
    """Independently recover counts and AL errors from AO's earlier joint half-ranks."""
    for pool, pattern in (("by_support", "001"), ("by_support_other", "except001"),
                          ("by_support_all", "0**")):
        for cell, summary in history[pool].items():
            p = ao_pairs._select(pattern, cell[0])
            n = ao_pairs._select("0**", cell[1])
            for row, prior in zip(summary["folds"], report["folds"], strict=True):
                panel = prior["HYP"]
                h = ao_pairs._hist(panel, p, n)
                if (np.asarray(panel["positive"])[p].sum() != row["positive"]
                        or np.asarray(panel["negative"])[n].sum() != row["negative"]
                        or h.sum() != 2 * row["pairs"]
                        or h[ao_pairs.AL == 1].sum() != sum(row["rank2"][4:])):
                    raise ValueError("AP support or AL error mass differs from AO history")


def _history(history, joint):
    """Check the 235-positive pool and its pure-NORM subset against AL's original flips."""
    allocation_history.check_public(history, joint)
    cell = joint["hyp_no_sttc_by_positive"]["01"]
    if cell["total"]["positive"] != 235:
        raise ValueError("Changed AP historical HYP cohort")
    # The previous graph audit independently counted both endpoints on this
    # same five-beat mask. Compare only populations, never previous predictions.
    reference = _read("an_graph")["audit"]["groups"]["HYP_235"]
    for key, panel in history["by_support"].items():
        for row, previous in zip(panel["folds"], reference, strict=True):
            subset = previous["support"][key]
            if (row["positive"], row["negative"], row["pairs"]) != (
                    subset["pos"], subset["neg"], subset["pairs"]):
                raise ValueError("AP beat support differs from the original HYP pool")
    prior = _read("al_pairs")
    for pool, key in (("all", "HYP_001_0"), ("norm", "HYP_001_norm")):
        old = al_pairs.summary(prior, key, route="fresh")
        for i, fold in enumerate(history["folds"]):
            row = fold[pool]
            pairs = row["positive"] * row["negative"]
            arms = row["arms"]
            loss = arms["APbase"]["shared"]
            for a in arms.values():
                if (pairs != old["pairs"][i] or a["old_fixed"] != old["fixed"][i]
                        or a["old_added"] != old["added"][i]
                        or any(not isfinite(x) or x % .5 or not 0 <= x <= pairs for x in a.values())
                        or a["shared"] + a["fixed"] != loss or a["added"] > pairs - loss):
                    raise ValueError("Inconsistent AP historical pair counts")
            if pool == "all":
                ref = cell["folds"][i]["vs"]["APbase"]
                if any(arms["AP"][k] != ref[v] for k, v in
                       (("fixed", "fixed"), ("added", "introduced"), ("shared", "shared"))):
                    raise ValueError("AP history disagrees with the HYP stratum")
            elif any(a[k] > fold["all"]["arms"][name][k] for name, a in arms.items() for k in a):
                raise ValueError("AP historical NORM subset exceeds the full pool")


def verify(data, pairs, joint, deploy, replay, verification, history):
    from . import allocation_verify

    _check(data)
    folds = data["folds"]
    old = _read("grouped_cross")["folds"]
    summary = _scores(data, names=NAMES, references={k: old[k] for k in REFS})
    _matched(data["matched_grid"], folds, names=("P", "AC", *NAMES))
    _pairs(pairs, folds, names=("P", "AC", *NAMES))
    cases.check_public(joint, folds)
    _anchors(joint, pairs)
    _history(history, joint)
    historical = _read("ao_pairs")
    ao_pairs.check_public(historical)
    _ao_support(history, historical)
    if (data["residual_folds"] != {k: trigger(folds["T"], k) for k in ("C", "D")}
            or data["decisions"] != {"AP": gate(data, joint)}):
        raise ValueError("AP decision drift")
    if allocation_verify.WIDTHS != WIDTHS:
        raise ValueError("Changed AP verification widths")
    allocation_verify.check_public(verification)
    for r, t in zip(verification["folds"], folds["T"], strict=True):
        if r["outer"] != t["fold"] or r["support"] + r["missing"] != t["n"]:
            raise ValueError("Different waveform and scoring populations")
    _partitions(replay, folds)
    for row in replay["partitions"]:
        if (row["missing_i"] != verification["summary"]["missing"]
                or row["missing"] != verification["summary"]["ac_missing"]):
            raise ValueError("Waveform and training fallback counts differ")
    _deployment(deploy, replay, folds, names=NAMES, phase="allocation", distinct_sources=True)
    _sources(deploy)
    return summary


def build():
    reports = list(map(_read, REPORTS))
    data, pairs, joint, deploy, _, _, history = reports
    summary = verify(*reports)
    table = _render(data, pairs, deploy, summary, names=NAMES, phase="allocation",
                    candidate="AP", pruned=PRUNED)
    rows = list(csv.DictReader(StringIO(table)))
    for row in rows:
        name = row["arm"]
        row["allocation_columns"] = WIDTHS[name]
        row["total_columns"] = 4310 + WIDTHS[name]
        row["mechanism_control"] = name in CONTROLS
        row["sttc_mi_control"] = name in STTC_CONTROLS
        for label, ref in REFERENCES.items():
            row["delta_vs_" + label] = f"{summary[name]['auroc'] - summary[ref]['auroc']:+.10f}"
            row["folds_up_vs_" + label] = sum(a["macro"]["auroc"] > b["macro"]["auroc"] for a, b in
                                              zip(data["folds"][name], data["folds"][ref], strict=True))
        grid = data["matched_grid"]["mean"][name]
        row["matched_10_10_sttc_hyp_auroc"] = f"{(grid['STTC']+grid['HYP'])/2:.10f}"
        for k in ("MI_norm", cases.HYP_NEG, cases.OTHER_REST):
            rate = joint["groups"][k]["mean_rate"][name]
            row[k + "_rate"] = "" if rate is None else f"{rate:.10f}"
        for group in PANELS:
            total = joint["groups"][group]["total"]
            vs = total["arms"][name]["vs"]
            for label, ref in (*REFERENCES.items(), ("AP", "AP")):
                for field in ("fixed", "introduced"):
                    row[f"{group}_{field}_vs_{label}"] = vs[ref][field] if ref in vs else ""
            for label, key in (("AC", "off_to_ap"), ("AL", "base_to_ap")):
                row[f"{group}_retained_AP_over_{label}"] = (
                    total[key]["fixed"][name]["correct"] if name != "AP" else "")
        tracked = joint["tracked"]["total"]
        row["hyp_recovered_JK_new_fn"] = tracked["new_fn"][name]["tp"]
        row["hyp_relapsed_JK_recovered_fn"] = tracked["recovered_fn"][name]["fn"]
        for pool in ("all", "norm"):
            for key in ("lost", "recovered"):
                row[f"hyp_235_{pool}_AL_fresh_{key}"] = sum(
                    r[pool]["arms"][name][key] for r in history["folds"])
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


if __name__ == "__main__":
    path = PUBLIC / "allocation_lineage.csv"
    text = build().encode("utf-8")
    if path.exists() and path.read_bytes() != text:
        raise ValueError("Published AP ledger differs")
    if not path.exists():
        path.write_bytes(text)
    print("Verified grouped-fit AP ledger")
