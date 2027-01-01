"""Public V evidence only. Never import a private artifact to validate the ledger."""

import csv
from io import StringIO

import pytest

from scripts.next_hl import enrichment_ledger as ledger


def test_enrichment_release_is_reproducible():
    text = ledger.build()
    assert (ledger.PUBLIC / "enrichment_lineage.csv").read_bytes() == text.encode()
    rows = list(csv.DictReader(StringIO(text)))
    assert tuple(row["arm"] for row in rows) == ledger.NAMES
    assert [row["arm"] for row in rows if row["gate"] != "not_eligible"] == ["V"]


def test_report_rounds_each_metric_from_source():
    data = ledger._read("grouped_enrichment")
    rates = ledger._read("enrichment_cases")["mi_norm_rate"]
    text = (ledger.PUBLIC / "enrichment_research.md").read_text(encoding="utf-8")
    for k in ("P", *ledger.NAMES):
        summary = data["summary"][k]
        mi = sum(r["classes"]["MI"]["auroc"] for r in data["folds"][k]) / 5
        group = summary["groups"]
        values = [f"{summary['auroc']:.8f}", f"{mi:.8f}", f"{rates[k]:.5%}",
                  f"{group['MI_only']['rate']:.5%}", f"{group['STTC_MI']['rate']:.5%}"]
        assert " | ".join(values) in text


@pytest.mark.parametrize("failure", ["support", "missing", "zero", "max"])
def test_observation_guards(failure):
    report = ledger._read("enrichment_verify")
    if failure == "support":
        report["pooled"]["supported"] -= 1
    elif failure == "missing":
        del report["folds"][0]["max_abs_error"]["V"]
    elif failure == "zero":
        report["boundaries"]["zero_mass_D_exact_zero"] = False
    else:
        report["max_abs_error"]["V"] = .1
    with pytest.raises(ValueError):
        ledger._observations(report)


@pytest.mark.parametrize("failure", ["gate", "whole", "fixed", "reference"])
def test_registration_cannot_be_rewritten(failure):
    reports = list(map(ledger._read, ledger.REPORTS))
    data = reports[0]
    if failure == "gate":
        data["decisions"]["V"]["pass_fit"] = not data["decisions"]["V"]["pass_fit"]
    elif failure == "whole":
        reports[4]["all_grid_max_abs_error"]["Vfull_vs_Pwhole"] = 2e-10
    elif failure == "fixed":
        data["matched_grid"]["mean"]["Vdup"]["macro"] += .01
    else:
        data["folds"]["P"][0]["n"] -= 1
    with pytest.raises(ValueError):
        ledger.verify(*reports)
