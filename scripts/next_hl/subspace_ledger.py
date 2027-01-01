"""Rebuild the grouped-fit AA decision, pruning comparisons and deployment ledger."""

import csv
from io import StringIO

from .constraint_ledger import _deployment, _read
from .decide import trigger
from .morphology_ledger import _matched, _render
from .observe import PARTS
from .spatial_ledger import _pairs, _scores
from .split import PUBLIC
from .subspace import NAMES, REFS, _check, gate
from .subspace_cases import check_public
from .subspace_fit import SAME


REPORTS = ("grouped_subspace", "subspace_pairs", "subspace_cases", "deploy_subspace", "subspace_replay")
RANKS = dict(AA=24, AAlow=24, AAperm=24, AAopen=408, AAmi0=0, AAhalf=12, AAall=24, AAoff=0)


def _partitions(replay, folds):
    rows = replay["partitions"]
    if replay["training_partitions_checked"] != 15 or [tuple(r["held"]) for r in rows] != list(PARTS):
        raise ValueError("Incomplete AA partition set")
    for row in rows:
        d = row["spectrum"]
        if (row["train"] != sum(r["n"] for r in folds["T"] if r["fold"] not in row["held"])
                or row["missing"] != 26 or not 48 <= d["rank"] <= 408
                or not d["b_retained_min"] > d["b_max"] * 1e-12 > 0
                or not -1e-7 <= d["rho_min"] <= d["rho_max"] <= 1+1e-7
                or set(d["gaps"]) != {"top12", "top24", "low24"}
                or not all(1e-10 <= v <= 1+1e-7 for v in d["gaps"].values())
                or not all(0 <= d[k] < 1e-7 for k in ("max_residual", "max_orthogonality_error"))):
            raise ValueError("Invalid AA support, rank or eigensystem")
        errors = row["max_error"]
        if (set(errors) != {"ridge", "mean", "subspace", "scores", "probability"}
                or set(row["controls"]) != set(SAME)
                or not all(0 <= e < (1e-7 if k in ("ridge", "subspace") else 2e-10)
                           for k, e in {**errors, **row["controls"]}.items())):
            raise ValueError("AA replay tolerance exceeded")
    for field, summary in (("controls", replay["all_grid_max_abs_error"]),
                           ("max_error", {**replay["max_abs_error"], "subspace": replay["max_subspace_error"]})):
        if summary != {k: max(r[field][k] for r in rows) for k in rows[0][field]}:
            raise ValueError("Wrong maximum replay error")


def verify(data, pairs, cases, deploy, replay):
    _check(data)
    folds = data["folds"]
    prior = _read("grouped_occupancy")["folds"]
    summary = _scores(data, names=NAMES, references={k: prior[k] for k in REFS})
    _matched(data["matched_grid"], folds, names=("P", *NAMES))
    _pairs(pairs, folds, names=("P", *NAMES))
    check_public(cases, folds)
    if (data["residual_folds"] != {k: trigger(folds["T"], k) for k in ("C", "D")}
            or data["decisions"] != {"AA": gate(data, cases)}):
        raise ValueError("AA decision drift")
    _partitions(replay, folds)
    _deployment(deploy, replay, folds, names=NAMES, phase="subspace", distinct_sources=False)
    return summary


def build():
    reports = list(map(_read, REPORTS))
    data, pairs, cases, deploy, _ = reports
    summary = verify(*reports)
    table = _render(data, pairs, deploy, summary, names=NAMES, phase="subspace",
                    candidate="AA", pruned=("AAmi0", "AAhalf", "AAoff"))
    rows = list(csv.DictReader(StringIO(table)))
    for row in rows:
        name = row["arm"]
        row["mi_Z_rank_limit"] = RANKS[name]
        row["other_Z_rank_limit"] = RANKS[name] if name in ("AAall", "AAoff") else 408
        row["delta_vs_P"] = f"{summary[name]['auroc'] - summary['P']['auroc']:+.10f}"
        row["folds_up_vs_P"] = sum(a["macro"]["auroc"] > b["macro"]["auroc"] for a, b in
                                   zip(data["folds"][name], data["folds"]["P"], strict=True))
        for k in ("MI_norm", "MI_only_HYP_neg"):
            rate = cases["groups"][k]["mean_rate"][name]
            row[k + "_rate"] = "" if rate is None else f"{rate:.10f}"
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


if __name__ == "__main__":
    path = PUBLIC / "subspace_lineage.csv"
    text = build()
    if path.exists() and path.read_bytes() != text.encode("utf-8"):
        raise ValueError("Published AA ledger differs")
    if not path.exists():
        path.write_text(text, encoding="utf-8", newline="\n")
    print("Verified fit-only AA ledger")
