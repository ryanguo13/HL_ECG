"""Rebuild the P decision and grouped-fit ledger from public aggregates only."""

import csv
from io import StringIO
from math import isclose

from .constraint_ledger import _deployment, _read
from .decide import trigger
from .morphology_ledger import _matched, _render
from .occupancy import CUTS, NAMES, REFS, equivalent, gate
from .occupancy_verify import SAMPLE, TOL
from .spatial_ledger import _pairs, _scores
from .split import FOLDS, PUBLIC

WIDTHS = dict(zip(NAMES, (408, 408, 408, 384, 24, 384, 384, 384, 768, 0), strict=True))
GRID_ERRORS = {"Pzero_vs_K", "Pmix_vs_Oenergy", "Pwide_vs_P", "Pwide_coef_vs_P", "Pwide_bias_vs_P"}
REPORTS = ("grouped_occupancy", "occupancy_pairs", "occupancy_cases", "deploy_occupancy",
           "occupancy_replay", "occupancy_verify")


def _observations(report, prior):
    rows, total = report["folds"], report["pooled"]
    if (report["split"] != "fit" or report["unsupported_exact_zero"] is not True
            or report["sample_per_supported_fold"] != SAMPLE or report["tolerance"] != TOL
            or [r["outer"] for r in rows] != list(FOLDS)
            or any(total[k] != sum(r[k] for r in rows) for k in ("n", "supported", "ticks", "common_ticks"))):
        raise ValueError("Bad P observation summary")
    for r, ref in zip([*rows, total], [*prior["folds"], prior["pooled"]], strict=True):
        q = r["rate_p10_p50_p90"]
        if (r["n"] != ref["n"] or r["supported"] != ref["valid"] or not r["supported"] >= SAMPLE
                or r["ticks"] % 40 or not 200 * r["supported"] <= r["ticks"] <= 980 * r["supported"]
                or not 0 <= r["common_ticks"] <= r["ticks"]
                or not isclose(r["fraction"], r["common_ticks"] / r["ticks"], rel_tol=0, abs_tol=1e-15)
                or len(q) != 3 or not 0 <= q[0] <= q[1] <= q[2] <= 1):
            raise ValueError("Bad P support or offset intersection")
    if (any(set(r["max_abs_error"]) != set(NAMES)
            or any(not 0 <= v <= TOL for v in r["max_abs_error"].values()) for r in rows)
            or report["max_abs_error"] != {k: max(r["max_abs_error"][k] for r in rows) for k in NAMES}):
        raise ValueError("Direct observation errors")


def verify(data, pairs, cases, deploy, replay, observation):
    from .occupancy_cases import check_public
    old = _read("grouped_constraint")["folds"]
    energy = _read("grouped_coherence")["folds"]["Oenergy"]
    folds = data["folds"]
    summary = _scores(data, names=NAMES, references={k: old[k] for k in REFS})
    _matched(data["matched_grid"], folds, names=NAMES)
    equivalent(folds, energy)
    if (data["residual_folds"] != {k: trigger(folds["T"], k) for k in ("C", "D")}
            or data["decisions"] != {"P": gate(data)}):
        raise ValueError("P decision drift")
    _pairs(pairs, folds, names=NAMES)
    check_public(cases, folds)
    _observations(observation, _read("energy_mass"))
    _deployment(deploy, replay, folds, names=NAMES, phase="occupancy", distinct_sources=True)
    errors = replay["all_grid_max_abs_error"]
    if (replay["training_partitions_checked"] != 15 or set(errors) != GRID_ERRORS
            or not all(0 <= v < TOL for v in errors.values())):
        raise ValueError("Incomplete P grid replay")
    return summary


def build():
    reports = list(map(_read, REPORTS))
    data, pairs, _, deploy, *_ = reports
    summary = verify(*reports)
    table = _render(data, pairs, deploy, summary, names=NAMES, phase="occupancy", candidate="P", pruned=CUTS)
    rows = list(csv.DictReader(StringIO(table)))
    for row in rows:
        name = row["arm"]
        row["new_columns"] = WIDTHS[name]
        for k in ("MI", "STTC", "CD", "MI_only", "STTC_MI"):
            suffix = "rate" if "_" in k else "auroc"
            row[f"matched_10_10_{k.lower()}_{suffix}"] = f"{data['matched_grid']['mean'][name][k]:.10f}"
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


if __name__ == "__main__":
    text = build()
    path = PUBLIC / "occupancy_lineage.csv"
    if path.exists() and path.read_bytes() != text.encode("utf-8"):
        raise ValueError("Published P ledger differs")
    if not path.exists():
        path.write_text(text, encoding="utf-8", newline="\n")
    print("Verified P fit-only release")
