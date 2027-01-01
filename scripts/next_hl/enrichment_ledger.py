"""Reconcile V's public fit-only decision with pairing, replay and CPU measurements."""

import csv
from io import StringIO

from .constraint_ledger import _deployment, _read
from .decide import trigger
from .enrichment import CUTS, NAMES, REFS, WIDTHS, equivalent, gate
from .morphology_ledger import _matched, _render
from .spatial_ledger import _pairs, _scores
from .split import PUBLIC

REPORTS = ("grouped_enrichment", "enrichment_pairs", "enrichment_cases", "deploy_enrichment",
           "enrichment_replay", "enrichment_verify")


def _observations(report):
    prior = _read("occupancy_verify")
    keys = ("empty_complement_exact_zero", "fewer_than_five_exact_zero",
            "zero_mass_D_exact_zero", "small_mass_finite")
    if (report["split"] != "fit" or report["sample_per_supported_fold"] != 32
            or report["tolerance"] != 2e-10 or report["unsupported_exact_zero"] is not True
            or report["boundaries"] != dict.fromkeys(keys, True) or report["pooled"] != prior["pooled"]):
        raise ValueError("Changed V support or fallback")
    for row, ref in zip(report["folds"], prior["folds"], strict=True):
        errors = row["max_abs_error"]
        if (any(row[k] != ref[k] for k in ref if k != "max_abs_error")
                or set(errors) != set(NAMES) or not all(0 <= v <= 2e-10 for v in errors.values())):
            raise ValueError("Changed V sampling or direct replay")
    if report["max_abs_error"] != {k: max(r["max_abs_error"][k] for r in report["folds"]) for k in NAMES}:
        raise ValueError("Changed V maximum error")


def verify(data, pairs, cases, deploy, replay, observation):
    from .enrichment_cases import check_public
    folds = data["folds"]
    prior = _read("grouped_occupancy")["folds"]
    refs = {k: prior[k] for k in REFS}
    summary = _scores(data, names=NAMES, references=refs)
    _matched(data["matched_grid"], folds, names=("P", *NAMES))
    equivalent(folds, prior["Pwhole"])
    _pairs(pairs, folds, names=("P", *NAMES))
    check_public(cases, folds)
    if (data["residual_folds"] != {k: trigger(folds["T"], k) for k in ("C", "D")}
            or data["decisions"] != {"V": gate(data, cases)}):
        raise ValueError("Changed V decision or residual groups")
    _observations(observation)
    _deployment(deploy, replay, folds, names=NAMES, phase="enrichment", distinct_sources=True)
    errors = replay["all_grid_max_abs_error"]
    if (replay["training_partitions_checked"] != 15 or set(errors) != {"Vfull_vs_Pwhole"}
            or not 0 <= errors["Vfull_vs_Pwhole"] < 2e-10):
        raise ValueError("Invalid Vfull grid replay")
    return summary


def build():
    reports = list(map(_read, REPORTS))
    data, pairs, cases, deploy, *_ = reports
    summary = verify(*reports)
    table = _render(data, pairs, deploy, summary, names=NAMES, phase="enrichment", candidate="V", pruned=CUTS)
    rows = list(csv.DictReader(StringIO(table)))
    for row in rows:
        name = row["arm"]
        row["new_columns"] = WIDTHS[name]
        row["delta_vs_P"] = f"{summary[name]['auroc'] - summary['P']['auroc']:+.10f}"
        row["folds_up_vs_P"] = sum(a["macro"]["auroc"] > b["macro"]["auroc"] for a, b in
                                   zip(data["folds"][name], data["folds"]["P"], strict=True))
        rate = cases["mi_norm_rate"][name]
        row["mi_vs_pure_norm_rate"] = "" if rate is None else f"{rate:.10f}"
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


if __name__ == "__main__":
    path = PUBLIC / "enrichment_lineage.csv"
    text = build()
    if path.exists() and path.read_bytes() != text.encode("utf-8"):
        raise ValueError("Published V ledger differs")
    if not path.exists():
        path.write_text(text, encoding="utf-8", newline="\n")
    print("Verified V fit-only release")
