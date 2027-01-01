"""Check and render the AL grouped-fit release using only public evidence."""

import csv
from hashlib import sha256
from io import StringIO

import numpy as np

from harness.evaluate_policy import _npy
from . import warp_cases as cases
from .warp import CONTROLS, NAMES, STTC_CONTROLS, REFS, _check, gate
from .constraint_ledger import _deployment, _read
from .decide import trigger
from .morphology_ledger import _matched, _render
from .observe import PARTS
from .orientation_ledger import _projection
from .spatial_ledger import DECISIONS, _pairs, _scores
from .split import PUBLIC

REPORTS = ("grouped_warp", "warp_pairs", "warp_cases",
           "deploy_warp", "warp_replay", "warp_verify")
CONTROL_ERRORS = ("off_AC", "same_AG", "unchanged_outputs", "duplicate_scores", "duplicate_penalty")
PRUNED = ("ALq", "ALr", "ALoff")
WIDTHS = dict(AL=336, ALshift=336, ALflip=336, ALsame=336, ALq=192, ALr=144, ALoff=0)


def _partitions(replay, folds):
    rows = replay["partitions"]
    if replay["training_partitions_checked"] != 15 or [tuple(r["held"]) for r in rows] != list(PARTS):
        raise ValueError("Incomplete AL training partitions")
    if len({row["missing_i"] for row in rows}) != 1 or not 0 <= rows[0]["missing_i"] <= 17072:
        raise ValueError("Inconsistent I fallback support")
    for row in rows:
        if (row["train"] != sum(r["n"] for r in folds["T"] if r["fold"] not in row["held"])
                or row["missing"] != 26 or set(row["controls"]) != set(CONTROL_ERRORS)
                or set(row["max_error"]) != {"ridge", "mean", "scores", "probability"}):
            raise ValueError("Invalid AL training support or controls")
        for key, err in {**row["controls"], **row["max_error"]}.items():
            if not 0 <= err < (1e-7 if key == "ridge" else 2e-10):
                raise ValueError("AL replay tolerance exceeded")
    for field, key in (("max_error", "max_abs_error"), ("controls", "all_grid_max_abs_error")):
        if replay[key] != {k: max(r[field][k] for r in rows) for k in rows[0][field]}:
            raise ValueError("Wrong maximum AL replay error")


def _sources(deploy):
    from . import warp_design as design, warp_verify
    if (tuple(WIDTHS) != NAMES or tuple(design.NAMES) != NAMES or warp_verify.WIDTHS != WIDTHS
            or tuple(design.CODES) != NAMES[:4] or {k: design.width(k) for k in NAMES} != WIDTHS):
        raise ValueError("Changed AL widths or order")
    thresholds = len(_npy(np.full(5, .5, dtype="<f8")))
    for name in NAMES:
        arm, source = deploy["arms"][name], design.source(name)
        if (arm["inference_sha256"] != sha256(source).hexdigest()
                or any(r["inference_bytes"] != len(source) or r["thresholds_bytes"] != thresholds
                       or not 0 <= r["max_absolute_error"] < 2e-10 for r in arm["folds"])):
            raise ValueError("Changed AL inference source, size or probability")


def _coverage(verification, folds):
    """Tie the matched-distance evidence to the actual outer-fold populations."""
    for r, t in zip(verification["folds"], folds["T"], strict=True):
        if r["outer"] != t["fold"] or r["support"] + r["missing"] != t["n"]:
            raise ValueError("Different waveform and scoring populations")
        n = r["support"] - r["short"]
        q, u = r["q_fallback"], r["r_fallback"]
        if not max(q, u) <= r["fallback"] <= min(n, q + u):
            raise ValueError("Invalid AL fallback union")
        for side in ("Q", "R"):
            baseline = r["energy"]["AL"][side]
            for name in ("ALshift", "ALflip"):
                control = r["energy"][name][side]
                # delta2 is a sum over strips. Compare mean squared changes.
                if (control["beats"] != r["timing"][side]["beats"]
                        or not abs(control["delta2"] - baseline["delta2"]) < r["support"] * 2e-10):
                    raise ValueError("Mismatched AL registration control")


def _transitions(row):
    """Reconcile the four ALoff-to-AL states with the AC deletion ledger."""
    states, arms = row["off_to_al"], row["arms"]
    ref = arms["AL"]["vs"]["AC"]
    expected = {k: ref[k] for k in ("fixed", "introduced", "shared")}
    expected["kept_correct"] = row["pairs"] - sum(expected.values())
    for name in NAMES:
        if (any(sum(states[k][name].values()) != v for k, v in expected.items())
                or sum(states[k][name]["wrong"] for k in expected) != arms[name]["loss"]
                or (name != "AL" and states["fixed"][name]["correct"] !=
                    arms[name]["vs"]["AL"]["retained_over_AC"])):
            raise ValueError("AL deletion outcomes disagree with the same pairs")


def _anchors(joint, pairs):
    old = _read("cross_cases")
    transfer = _read("transfer_cases")
    names = joint["models"]
    slots = [names.index(k) for k in REFS]
    prev = [old["models"].index(k) for k in REFS]
    same = [*slots, names.index("ALsame")]
    prior = [transfer["models"].index(k) for k in (*REFS, "AG")]
    i, j = names.index("AC"), names.index("ALoff")
    for g, panel in joint["groups"].items():
        for row in panel["folds"]:
            _transitions(row)
        for a, b, c in zip(panel["patterns"], old["groups"][g]["patterns"],
                           transfer["groups"][g]["patterns"], strict=True):
            if a["ties"][same[-1]] != c["ties"][prior[-1]]:
                raise ValueError("ALsame differs from AG on ties")
            for field in ("rank2", "fn", "fp"):
                if (any(bits[i] != bits[j] for bits, n in a[field].items() if n)
                        or _projection(a[field], slots) != _projection(b[field], prev)):
                    raise ValueError("ALoff or published reference outcomes changed")
                if _projection(a[field], same) != _projection(c[field], prior):
                    raise ValueError("ALsame differs from AG on the same pairs or decisions")
    for a, c in zip(joint["tracked"]["patterns"], transfer["tracked"]["patterns"], strict=True):
        if (set(a) != set(c) or any(_projection(a[k], same) != _projection(c[k], prior) for k in c)):
            raise ValueError("ALsame differs from AG on historical J/K cohorts")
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
    """Compare any arm with ALsame on the two published half-loss layers."""
    first, second = (joint["models"].index(k) for k in ("ALsame", name))
    sums = [0, 0]
    for row in joint["groups"][group]["patterns"]:
        for bits, count in row["rank2"].items():
            if bits[first] != bits[second]:
                sums[int(bits[second])] += count
    return tuple(x/2 for x in sums)


def verify(data, pairs, joint, deploy, replay, verification):
    from . import warp_verify

    _check(data)
    folds = data["folds"]
    old = _read("grouped_cross")["folds"]
    summary = _scores(data, names=NAMES, references={k: old[k] for k in REFS})
    _matched(data["matched_grid"], folds, names=("P", "AC", *NAMES))
    _pairs(pairs, folds, names=("P", "AC", *NAMES))
    cases.check_public(joint, folds)
    _anchors(joint, pairs)
    ag = _read("grouped_transfer")["folds"]["AG"]
    for row, ref in zip(folds["ALsame"], ag, strict=True):
        if any(row[k] != ref[k] for k in ("chosen", "classes", "groups", "decisions")):
            raise ValueError("Same-phase results differ from AG")
    if (data["residual_folds"] != {k: trigger(folds["T"], k) for k in ("C", "D")}
            or data["decisions"] != {"AL": gate(data, joint)}):
        raise ValueError("AL decision drift")
    warp_verify.check_public(verification)
    _coverage(verification, folds)
    _partitions(replay, folds)
    for row in replay["partitions"]:
        if (row["missing_i"] != verification["summary"]["missing"]
                or row["missing"] != verification["summary"]["ac_missing"]):
            raise ValueError("Waveform and training fallback counts differ")
    _deployment(deploy, replay, folds, names=NAMES, phase="warp", distinct_sources=True)
    _sources(deploy)
    return summary


def build():
    reports = list(map(_read, REPORTS))
    data, pairs, joint, deploy = reports[:4]
    summary = verify(*reports)
    table = _render(data, pairs, deploy, summary, names=NAMES, phase="warp",
                    candidate="AL", pruned=PRUNED)
    rows = list(csv.DictReader(StringIO(table)))
    for row in rows:
        name = row["arm"]
        row["warp_columns"] = WIDTHS[name]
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
            for base in ("P", "AC", "AL"):
                for field in ("fixed", "introduced"):
                    row[f"{group}_{field}_vs_{base}"] = vs[base][field] if base in vs else ""
            row[group + "_retained_AL_over_AC"] = vs["AL"]["retained_over_AC"] if "AL" in vs else ""
            for key, value in zip(("fixed", "introduced"), _same_pairs(joint, group, name), strict=True):
                row[f"{group}_{key}_vs_ALsame"] = value
        tracked = joint["tracked"]["total"]
        row["hyp_recovered_JK_new_fn"] = tracked["new_fn"][name]["tp"]
        row["hyp_relapsed_JK_recovered_fn"] = tracked["recovered_fn"][name]["fn"]
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


if __name__ == "__main__":
    path = PUBLIC / "warp_lineage.csv"
    text = build().encode("utf-8")
    if path.exists() and path.read_bytes() != text:
        raise ValueError("Published AL ledger differs")
    if not path.exists():
        path.write_bytes(text)
    print("Verified grouped-fit AL ledger")
