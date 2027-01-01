"""Rebuild P using public aggregate results. No model, prediction or waveform access."""

import csv
from io import StringIO

import pytest

from scripts.next_hl import occupancy_ledger as ledger
from scripts.next_hl.split import PUBLIC


def test_public_p_ledger_and_candidate_are_exact():
    text = ledger.build()
    assert text.encode("utf-8") == (PUBLIC / "occupancy_lineage.csv").read_bytes()
    table = list(csv.DictReader(StringIO(text)))
    assert [r["arm"] for r in table] == list(ledger.NAMES)
    assert [r["arm"] for r in table if r["gate"] != "not_eligible"] == ["P"]
    assert [r["arm"] for r in table if r["role"] == "pruned"] == list(ledger.CUTS)
    assert all(int(r["new_columns"]) == ledger.WIDTHS[r["arm"]] for r in table)


@pytest.mark.parametrize("field", ["gate", "fold", "grid", "bias", "support", "raw", "deployment", "pair"])
def test_public_p_rejects_changes(field):
    parts = list(map(ledger._read, ledger.REPORTS))
    data, pairs, _, deploy, replay, obs = parts
    if field == "gate":
        result = data["decisions"]["P"]
        result["pass_fit"] = not result["pass_fit"]
    elif field == "fold":
        data["folds"]["Pwide"][1]["classes"]["CD"]["auroc"] = .4
    elif field == "grid":
        data["matched_grid"]["mean"]["Pshift"]["macro"] = .2
    elif field == "bias":
        replay["all_grid_max_abs_error"]["Pwide_bias_vs_P"] = 2e-10
    elif field == "support":
        obs["folds"][0]["ticks"] += 40
    elif field == "raw":
        obs["folds"][1]["max_abs_error"]["Pmix"] = 1e-6
    elif field == "deployment":
        deploy["arms"]["P"]["folds"][0]["n"] = 1
    else:
        pairs["groups"]["MI_only"]["folds"][1]["arms"]["P"]["vs"]["K"]["fixed"] += 1
    with pytest.raises(ValueError):
        ledger.verify(*parts)
