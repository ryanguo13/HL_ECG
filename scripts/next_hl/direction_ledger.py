"""Verify and reproduce the public, grouped-fit AB ledger without private data."""

import csv
from hashlib import sha256
from io import StringIO

import numpy as np

from harness.evaluate_policy import _npy
from . import direction_design as design
from .aa_endpoints import _row as _mi_cell
from .constraint_ledger import _deployment, _read
from .decide import trigger
from .direction import CONTROLS, NAMES, REFS, _check, gate
from .direction_cases import HYP_NEG, MODELS, OTHER_REST, check_public
from .direction_fit import SAME
from .morphology_ledger import _matched, _render
from .observe import PARTS
from .spatial_ledger import _pairs, _scores
from .split import FOLDS, PUBLIC

REPORTS = ("grouped_direction", "direction_pairs", "direction_cases", "deploy_direction", "direction_replay")
PRUNED = ("ABq", "ABs", "ABoff")
WIDTHS = dict(AB=408, ABalt=408, ABabs=408, ABmean=408, ABpool=408, ABq=24, ABs=384, ABoff=0)


def _partitions(replay, folds):
    rows = replay["partitions"]
    if replay["training_partitions_checked"] != 15 or [tuple(r["held"]) for r in rows] != list(PARTS):
        raise ValueError("Incomplete AB partition set")
    for row in rows:
        if (row["train"] != sum(r["n"] for r in folds["T"] if r["fold"] not in row["held"])
                or row["missing"] != 26):
            raise ValueError("Invalid AB training or missing support")
        errors = row["max_error"]
        if (set(errors) != {"ridge", "mean", "scores", "probability"} or set(row["controls"]) != set(SAME)
                or not all(0 <= e < (1e-7 if k == "ridge" else 2e-10)
                           for k, e in {**errors, **row["controls"]}.items())):
            raise ValueError("AB replay tolerance exceeded")
    for field, key in (("max_error", "max_abs_error"), ("controls", "all_grid_max_abs_error")):
        if replay[key] != {k: max(r[field][k] for r in rows) for k in rows[0][field]}:
            raise ValueError("Wrong maximum replay error")


def _sources(deploy):
    if (MODELS != REFS + NAMES or tuple(WIDTHS) != NAMES or tuple(design.NAMES) != NAMES
            or {k: design.width(k) for k in NAMES} != WIDTHS):
        raise ValueError("Changed AB arm order or number of columns")
    thresholds = len(_npy(np.full(5, .5, dtype="<f8")))
    for name in NAMES:
        arm, source = deploy["arms"][name], design.source(name)
        if (arm["inference_sha256"] != sha256(source).hexdigest()
                or any(r["inference_bytes"] != len(source) or r["thresholds_bytes"] != thresholds
                       or not 0 <= r["max_absolute_error"] < 2e-10 for r in arm["folds"])):
            raise ValueError("Changed AB inference source, size or probability")


def _anchors(cases, pairs):
    """Cross-check the independent K pairs and the AAmi0 ranking on the extra MI slices."""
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
                    raise ValueError("Different K comparison in AB joint masks")
    old = _read("subspace_cases")["groups"]
    for key in ("MI_norm", HYP_NEG):
        for row, prior in zip(groups[key]["folds"], old[key]["folds"], strict=True):
            now, then = row["arms"]["ABoff"], prior["arms"]["AAmi0"]
            if (any(now[k] != then[k] for k in ("loss", "ties", "fn", "fp"))
                    or any(now["vs"][k] != then["vs"][k] for k in REFS)):
                raise ValueError("ABoff does not recover the original MI subgroup")
    for row, part in zip(groups[OTHER_REST]["folds"], _read("aa_endpoints")["partitions"], strict=True):
        previous = _mi_cell(part, "other/rest")
        loss = sum(previous["full"][k] for k in ("both_fixed", "aa_fixed", "perm_fixed", "all_wrong"))
        if (any(row[k] != previous[k] for k in ("positive", "negative", "pairs"))
                or row["arms"]["ABoff"]["loss"] != loss
                or row["arms"]["ABoff"]["ties"] != previous["ties"]["AAmi0"]):
            raise ValueError("Different ABoff ranking on MI_other_rest")


def verify(data, pairs, cases, deploy, replay):
    _check(data)
    folds = data["folds"]
    prior = _read("grouped_occupancy")["folds"]
    summary = _scores(data, names=NAMES, references={k: prior[k] for k in REFS})
    _matched(data["matched_grid"], folds, names=("P", *NAMES))
    _pairs(pairs, folds, names=("P", *NAMES))
    check_public(cases, folds)
    _anchors(cases, pairs)
    if (data["residual_folds"] != {k: trigger(folds["T"], k) for k in ("C", "D")}
            or data["decisions"] != {"AB": gate(data, cases)}):
        raise ValueError("AB decision drift")
    _partitions(replay, folds)
    _deployment(deploy, replay, folds, names=NAMES, phase="direction", distinct_sources=True)
    _sources(deploy)
    return summary


def build():
    reports = list(map(_read, REPORTS))
    data, pairs, cases, deploy, _ = reports
    summary = verify(*reports)
    table = _render(data, pairs, deploy, summary, names=NAMES, phase="direction",
                    candidate="AB", pruned=PRUNED)
    rows = list(csv.DictReader(StringIO(table)))
    for row in rows:
        name = row["arm"]
        row["direction_columns"] = WIDTHS[name]
        row["total_columns"] = 3350 + WIDTHS[name]
        row["mechanism_control"] = name in CONTROLS
        row["delta_vs_P"] = f"{summary[name]['auroc'] - summary['P']['auroc']:+.10f}"
        row["folds_up_vs_P"] = sum(a["macro"]["auroc"] > b["macro"]["auroc"] for a, b in
                                   zip(data["folds"][name], data["folds"]["P"], strict=True))
        row["matched_10_10_mi_auroc"] = f"{data['matched_grid']['mean'][name]['MI']:.10f}"
        for k in ("MI_norm", HYP_NEG, OTHER_REST):
            rate = cases["groups"][k]["mean_rate"][name]
            row[k + "_rate"] = "" if rate is None else f"{rate:.10f}"
        vs = cases["groups"]["MI"]["total"]["arms"][name]["vs"]
        for base in ("P", "AB"):
            for field in ("fixed", "introduced"):
                row[f"mi_{field}_vs_{base}"] = vs[base][field] if base in vs else ""
        row["mi_retained_AB_over_P"] = vs["AB"]["retained_over_P"] if "AB" in vs else ""
        tracked = cases["tracked"]["total"]
        row["hyp_recovered_JK_new_fn"] = tracked["new_fn"][name]["tp"]
        row["hyp_relapsed_JK_recovered_fn"] = tracked["recovered_fn"][name]["fn"]
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


if __name__ == "__main__":
    path = PUBLIC / "direction_lineage.csv"
    text = build()
    if path.exists() and path.read_bytes() != text.encode("utf-8"):
        raise ValueError("Published AB ledger differs")
    if not path.exists():
        path.write_text(text, encoding="utf-8", newline="\n")
    print("Verified grouped-fit AB ledger")
